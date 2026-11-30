# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Periodic tiled MACE-ER on several GPUs of one node: one process per GPU.

Rank 0 (this process) owns a share of the tiles and the global long-range term (PME, e.g. the lean PME).
Ranks 1..W-1 are spawned workers that own the other tiles. Per step:
  pass 1  every rank evaluates its tiles without gradients -> owner energies and raw charges
  LR      rank 0 projects/filters the charges, evaluates PME, gets E_lr, F_lr and dE/dq_raw
  pass 2  every rank recomputes its tiles and backpropagates sum(e) + sum(dE/dq * q_raw) -> forces
On a neighbour-list refresh every rank builds the tile-local compact candidate edges of its own tiles only
(erstream.core.tiles: cell list restricted to owners + hops x (rc + skin)); no rank holds a full-system edge list and no
edge arrays are shipped. Numerics per tile are those of TiledPeriodic.

Options
  comm='queue' (default)  N-sized arrays move through CPU tensors over multiprocessing queues.
  comm='nccl'             N-sized arrays move GPU to GPU with torch.distributed/NCCL (erstream.multigpu.comm): positions and
                          dE/dq are broadcast, owner energies/charges and forces (+ Born pieces) are reduced onto
                          rank 0. Only small control messages use the queues. One queue message per step.
  single_forward=False    True: pass 1 keeps every tile graph and pass 2 is only the backward (as mproc2), i.e. one
                          model forward per step instead of two, at the cost of holding all tile graphs of a rank.
                          With born='pair' both passes run on the unrolled (atom, image) tiles.
  prune=False             True: owner-pruned interaction layers on every rank (erstream.core.prune; self-checked, falls
                          back to the stock forward); tile_info() reports per rank whether it engaged.

Worker model loading is generic: cfg = dict(paths=[...], preimport=[module names whose install() to call],
model=checkpoint path, double=bool, head=None, here=source directory).
"""
import time

import torch
import torch.multiprocessing as mp

from erstream.multigpu.protocol import WorkerProtocol, worker_entry

from erstream.core.periodic import TiledPeriodic
from erstream.core.tiles import TileSet


def load_engine(cfg, device):
    from erstream.models import ModelSpec
    eng, _ = ModelSpec(**cfg['spec']).load(device)
    return eng.model, eng


def _scatter(n, dev, idx_l, f_l, pieces, base_force=None):
    """One (n, 3) or (n, 12) FP64 buffer: forces (+ base) and, with Born pieces, sum T over nodes + sum U over owners."""
    buf = torch.zeros(n, 12 if pieces is not None else 3, dtype=torch.float64, device=dev)
    f = buf[:, :3]
    if base_force is not None:
        f += base_force
    for idx, g in zip(idx_l, f_l):
        f.index_add_(0, idx, g)
    if pieces is not None:
        z = buf[:, 3:].view(n, 3, 3)
        tn, tt, to, uu = pieces
        for a, t in zip(tn, tt):
            z.index_add_(0, a, t)
        for a, u in zip(to, uu):
            z.index_add_(0, a, u)
    return buf


def _peaks(dev):
    return dict(allocated_bytes=torch.cuda.max_memory_allocated(dev),
                reserved_bytes=torch.cuda.max_memory_reserved(dev), alloc_GB=round(torch.cuda.max_memory_allocated(dev) / 1e9, 2), reserved_GB=round(torch.cuda.max_memory_reserved(dev) / 1e9, 2))


def _worker(rank, cfg, inq, outq):
    worker_entry(_worker_impl, rank, cfg, inq, outq)


def _worker_impl(rank, cfg, inq, outq):
    torch.cuda.set_device(cfg['devices'][rank])
    dev = torch.device(cfg['devices'][rank])
    from erstream.profiling import enable
    prof = enable(cfg['devices'][rank])
    if prof is not None:
        prof.bind(inq, {'get': 'control_queue_wait'})
        prof.bind(outq, {'put': 'result_queue_enqueue'})
    scatter = _scatter if prof is None else prof.wrap('scatter_force_born', _scatter)
    comm = None
    try:
        model, eng = load_engine(cfg, dev)
        rc = float(eng.get_rcut()); hops = int(getattr(eng, 'receptive_hops', None) or eng.num_interactions)
        tl = TileSet(eng, rc, hops, cfg.get('prune', False), profile=prof, topology_backend=cfg.get('topology_backend', 'auto'), tile_grid=cfg.get('tile_grid'),
                     bucket_policy=cfg.get('bucket_policy','legacy'),observe_tiles=cfg.get('observe_tiles',False), pair_schedule=cfg.get('pair_schedule', 'auto'), cuda_graphs=cfg.get('cuda_graphs'))
        tl.slab_axis = cfg.get('slab_axis')
        lookup = {int(z): i for i, z in enumerate(model.atomic_numbers)}
        n = None; pending = []
    except Exception:
        raise
    if cfg.get('_nccl'):
        outq.put(('loaded', rank))
        from erstream.multigpu.comm import Comm
        comm = Comm(rank, *cfg['_nccl'], device=cfg['devices'][rank], profile=prof)
    outq.put(('ready', rank))
    while True:
        msg = inq.get()
        kind = msg[0]
        try:
            if kind == 'charge_sign':
                tl.reporting_charge_sign = float(msg[1])
                outq.put(('charge_sign', rank, tl.reporting_charge_sign))
                continue
            if kind == 'profile_reset':
                prof.reset(); continue
            if kind == 'profile':
                start = time.perf_counter()
                for wk in pending:
                    wk.wait()
                prof.sync()
                prof.phases['final_reduce_wait'] = time.perf_counter() - start
                outq.put(('profile', rank, dict(prof.phases))); continue
            if kind == 'stop':
                break
            if kind == 'numbers':
                tl.nt = torch.tensor([lookup[int(z)] for z in msg[1].tolist()], dtype=torch.int64, device=dev); n = len(tl.nt); continue
            if kind == 'stats':
                outq.put(('stats', rank, _peaks(dev)))
                if msg[1]:
                    torch.cuda.reset_peak_memory_stats(dev)
                continue
            if kind == 'observe_tiles':
                tl.observe_tiles=bool(msg[1]); continue
            if kind == 'info':
                outq.put(('info', rank, tl.info())); continue
            if kind == 'topo':                                      # queue path: positions and tiles as CPU tensors
                _, rcpu, cell, skin, tiles, born = msg
                tl.rebuild(rcpu.to(dev), cell.to(dev), skin, [t.to(dev) for t in tiles], born)
                if prof is not None: prof.sync()
                outq.put(('topo', rank)); continue
            if kind == 'topo_nccl':                                 # positions and tile order broadcast from rank 0
                _, cell, skin, counts, born = msg
                r = comm.bcast(torch.empty(n, 3, dtype=torch.float64, device=dev))
                order = comm.bcast(torch.empty(n, dtype=torch.int64, device=dev))
                tiles = list(torch.split(order, counts))
                tl.rebuild(r, cell.to(dev), skin, tiles[rank::comm.world], born)
                continue
            if kind == 'step_nccl':                                 # whole step: no host round trip, no host sync
                born, single = msg[1], msg[2]
                pme = msg[3] if len(msg) > 3 else None
                virial = msg[4] if len(msg) > 4 else False
                tl.cell = msg[5].to(dev)
                r = comm.bcast(torch.empty(n, 3, dtype=torch.float64, device=dev))
                o, e, q = tl.pass1(r, born, single)
                eq = torch.zeros(2, n, dtype=torch.float64, device=dev)
                for oo, ee, qq in zip(o, e, q):
                    eq[0, oo] = ee; eq[1, oo] = qq
                for wk in pending:
                    wk.wait()
                pending = [comm.reduce(eq)]; del o, e, q
                if pme is not None:                     # distributed PME: every rank takes part in the solve
                    from erstream.solvers.dist_pme import run_rank
                    if prof is not None: run_rank = prof.wrap('long_range_distributed', run_rank)
                    mesh_, alpha_, order_, cell_ = pme[:4]
                    qall = comm.bcast(torch.empty(n, dtype=torch.float64, device=dev))
                    own = torch.cat([t.A[:t.nown] for t in tl.tiles]) if tl.tiles else torch.empty(0, dtype=torch.int64, device=dev)
                    run_rank(comm, r, qall, own, cell_.to(dev), alpha_, mesh_, order_, virial)
                    if len(pme) > 4:
                        from erstream.core.slab import allreduce_moments
                        allreduce_moments(comm, r, qall, own, cell_.to(dev), pme[4])
                    del qall, own
                dq = comm.bcast(torch.empty(n, dtype=torch.float64, device=dev))
                buf = tl.pass2_buffer(dq, n, compute_virial=virial)
                pending.append(comm.reduce(buf))
                if virial:
                    pending.append(comm.reduce(tl.virial))
                del buf, eq
                continue
            if kind == 'pass1':
                if prof is not None: prof.sync()
                t0 = time.perf_counter()
                born, single = (msg[2], msg[3]) if len(msg) > 3 else (False, False)
                tl.cell = msg[4].to(dev)
                o, e, q = tl.pass1(msg[1].to(dev, non_blocking=True), born, single)
                payload = (torch.cat(o).cpu(), torch.cat(e).cpu(), torch.cat(q).cpu())
                if prof is not None:
                    prof.sync()
                    prof.phases['queue_pass1_transfer_compute'] = time.perf_counter() - t0
                outq.put(('pass1', rank, payload, time.perf_counter() - t0)); continue
            if kind == 'pass2':
                if prof is not None: prof.sync()
                t0 = time.perf_counter()
                idx_l, f_l, pieces = tl.pass2(msg[1].to(dev, non_blocking=True), msg[2])
                payload = (torch.cat(idx_l).cpu(), torch.cat(f_l).cpu())
                if msg[2]:
                    payload += (tl.virial.cpu(),)
                if pieces is not None:
                    payload += (tuple(torch.cat(x).cpu() for x in pieces),)
                if prof is not None:
                    prof.sync()
                    prof.phases['queue_pass2_transfer_compute'] = time.perf_counter() - t0
                outq.put(('pass2', rank, payload, time.perf_counter() - t0)); continue
        except Exception:                                           # surface worker failures to rank 0
            raise
    if comm is not None:
        try:
            comm.close()
        except Exception:
            if not comm.broken:
                raise


class ProcTiledPeriodic(WorkerProtocol, TiledPeriodic):
    """Multi-GPU (single node) version of TiledPeriodic. `gpus` processes, rank 0 = this process on cuda:0.

    comm: 'queue' (CPU tensors over multiprocessing queues) or 'nccl' (GPU-direct, erstream.multigpu.comm).
    single_forward: keep the tile graphs from pass 1 and only backpropagate in pass 2 (more memory).
    """

    def __init__(self, engine, metadata, cell, *, lr_term, gpus, cfg, comm='queue', single_forward=False,
                 nccl_timeout_s=900, **kw):
        if not engine.has_long_range:
            raise ValueError('short-range multi-GPU execution is not supported')
        super().__init__(engine, metadata, cell, lr_term=lr_term, **kw)
        if comm not in ('queue', 'nccl'):
            raise ValueError(f"comm must be 'queue' or 'nccl', got {comm!r}")
        self.devices = cfg['devices']
        self.W = int(gpus)
        self.comm_mode = comm; self.single_forward = bool(single_forward)
        self.comm = None
        self._tl = self._ts = TileSet(self.engine, self.rc, self.hops, self.prune, profile=self._rank_profile, topology_backend=self.topology_backend, tile_grid=self.tile_key_grid(),
                                                       bucket_policy=self.bucket_policy, observe_tiles=self.observe_tiles, pair_schedule=self.pair_schedule, cuda_graphs=self.cuda_graphs)
        self._tl.slab_axis = cfg.get('slab_axis')
        cfg = dict(cfg, pair_schedule=self.pair_schedule, cuda_graphs=self.cuda_graphs, topology_backend=self.topology_backend, tile_grid=self.tile_key_grid(), bucket_policy=self.bucket_policy, observe_tiles=self.observe_tiles, prune=self.prune)
        ctx = mp.get_context('spawn')
        self.inqs = [None] + [ctx.Queue() for _ in range(1, self.W)]
        self.outq = ctx.Queue()
        use_nccl = comm == 'nccl' and self.W > 1
        if use_nccl:
            from erstream.multigpu.comm import new_init_path
            path = new_init_path()
            cfg = dict(cfg, _nccl=(self.W, path, nccl_timeout_s))
        self.procs = [ctx.Process(target=_worker, args=(w, cfg, self.inqs[w], self.outq), daemon=True) for w in range(1, self.W)]
        try:
            for p in self.procs:
                p.start()
            if use_nccl:
                for _ in range(1, self.W):
                    self._get('loaded')
            if use_nccl:
                from erstream.multigpu.comm import Comm
                self.comm = Comm(0, self.W, path, nccl_timeout_s, device=cfg['devices'][0], profile=self._rank_profile)       # blocks until every worker has joined
            if self.comm is not None:
                self.comm.check = self._check_workers
            for _ in range(1, self.W):
                self._get('ready')
        except BaseException:
            try:
                self._check_workers()
            finally:
                self._failed()
            raise
        self._scatter = _scatter if self._rank_profile is None else self._rank_profile.wrap('scatter_force_born', _scatter)
        self._wt = {}
        if self._rank_profile is not None:
            self._rank_profile.bind(self, {'_get': 'result_queue_receive_wait'})

    def set_numbers(self, numbers):
        super().set_numbers(numbers)
        self._tl.nt = self.node_type
        z = torch.as_tensor([int(x) for x in numbers])
        for w in range(1, self.W):
            self.inqs[w].put(('numbers', z))

    def gpu_peaks(self, reset=False):
        """Peak memory per GPU: this process on every device it touched, and each worker process on its own GPU."""
        out = {f'rank0_cuda{d}': _peaks(d) for d in self.devices}
        for w in range(1, self.W):
            self.inqs[w].put(('stats', bool(reset)))
        for _ in range(1, self.W):
            _, rank, pk = self._get('stats'); out[f'worker{rank}_cuda{rank}'] = pk
        if reset:
            for d in self.devices:
                torch.cuda.reset_peak_memory_stats(d)
        return out

    def tile_info(self):
        """Per rank: tile counts, stored topology bytes and the prune state (requested/engaged/fallback + self-check)."""
        out = {'rank0': self._tl.info()}
        for w in range(1, self.W):
            self.inqs[w].put(('info',))
        for _ in range(1, self.W):
            _, rank, inf = self._get('info'); out[f'rank{rank}'] = inf
        return out

    def __call__(self, positions):
        try:
            self._check_workers()
            return self._call_nccl(positions) if self.comm is not None else self._call_queue(positions)
        except BaseException:
            self._failed()
            raise

    def _finish(self, t0, times, n, e_node, q_raw, lr, force, born):
        return super()._finish(t0, times, n, e_node, q_raw, lr, force, born, devices=self.W, comm=self.comm_mode,
                               single_forward=self.single_forward, workers=dict(self._wt))

    def _call_nccl(self, positions):
        if self._rank_profile is not None:
            from erstream.profiling import begin
            begin(self)
        t0 = time.perf_counter(); times = {}

        def tick(name, t=[time.perf_counter()]):
            if self._rank_profile is not None: torch.cuda.synchronize(self.devices[0])
            now = time.perf_counter(); times[name] = times.get(name, 0.) + now - t[0]; t[0] = now

        r = positions.detach().to(self.devices[0], torch.float64).contiguous()
        n = len(r); dev = r.device
        cell = self.cell.to(dev)
        skin = max(self.skin, 0.)
        born, single = bool(self.born), self.single_forward
        if self._need_rebuild(r):
            order, counts = self._tile_order(r, cell)
            ccpu = cell.cpu()
            for w in range(1, self.W):
                self.inqs[w].put(('topo_nccl', ccpu, skin, counts, born))
            self.comm.bcast(r); self.comm.bcast(order)
            tiles = list(torch.split(order, counts))
            self._tl.rebuild(r, cell, skin, tiles[0::self.W], born)
            self._topo_born = bool(self.born)
            self._remember_build(r, cell); self.rebuilds += 1
        self._tl.cell = cell
        tick('graph')
        step_cell = cell.cpu()
        pme = None
        if getattr(self, 'dist_pme', None) is not None:
            mesh_, alpha_, order_ = self.dist_pme
            pme = (mesh_, alpha_, order_, step_cell)
            if getattr(self, 'slab_axis', None) is not None:
                pme += (self.slab_axis,)
        for w in range(1, self.W):
            self.inqs[w].put(('step_nccl', born, single, pme, self.compute_virial, step_cell))
        self.comm.bcast(r)
        o_l, e_l, q_l = self._tl.pass1(r, born, single)
        eq = torch.zeros(2, n, dtype=torch.float64, device=dev)
        for o, e, q in zip(o_l, e_l, q_l):
            eq[0, o] = e; eq[1, o] = q
        del o_l, e_l, q_l
        self.comm.wait(self.comm.reduce(eq), self._check_workers)
        e_node, q_raw = eq[0], eq[1]
        tick('pass1')
        from erstream.solvers.lr_global import long_range_global
        if self._rank_profile is not None:
            long_range_global = self._rank_profile.wrap('long_range', long_range_global)
        lr = long_range_global(r, cell, q_raw, dev, torch.float64, total_charge=self.total_charge,
                               term=self.term, charge_filter=self.engine.trained_charge_filter, ev=self,
                               compute_virial=self.compute_virial)
        tick('long_range')
        dq = lr['dE_dq'].detach().to(torch.float64).contiguous()
        self.comm.bcast(dq)
        buf = self._tl.pass2_buffer(dq, n, base_force=lr['force_long_range'], compute_virial=self.compute_virial)
        self.comm.wait(self.comm.reduce(buf), self._check_workers)
        if self.compute_virial:
            self.comm.wait(self.comm.reduce(self._tl.virial), self._check_workers)
            lr['virial'] = self._tl.virial + lr['virial_long_range']
        force = buf[:, :3].contiguous() if born else buf
        bec = None
        if born:
            bec = buf[:, 3:].reshape(n, 3, 3) * 0.5
            bec += lr['charge'].double()[:, None, None] * torch.eye(3, dtype=torch.float64, device=dev)
        tick('pass2')
        return self._finish(t0, times, n, e_node, q_raw, lr, force, bec)

    def _call_queue(self, positions):
        if self._rank_profile is not None:
            from erstream.profiling import begin
            begin(self)
        t0 = time.perf_counter(); times = {}

        def tick(name, t=[time.perf_counter()]):
            if self._rank_profile is not None: torch.cuda.synchronize(self.devices[0])
            now = time.perf_counter(); times[name] = times.get(name, 0.) + now - t[0]; t[0] = now

        r = positions.detach().to(self.devices[0], torch.float64)
        n = len(r)
        cell = self.cell.to(r.device)
        skin = max(self.skin, 0.)
        born, single = bool(self.born), self.single_forward
        if self._need_rebuild(r):
            tiles = self._tiles_frac(r, cell)
            groups = [tiles[w::self.W] for w in range(self.W)]
            rcpu, ccpu = r.cpu(), cell.cpu()
            for w in range(1, self.W):
                self.inqs[w].put(('topo', rcpu, ccpu, skin, [t.cpu() for t in groups[w]], born))
            self._tl.rebuild(r, cell, skin, groups[0], born)
            self._topo_born = bool(self.born)
            for _ in range(1, self.W):
                self._get('topo')
            self._remember_build(r, cell); self.rebuilds += 1
        self._tl.cell = cell
        tick('graph')
        rcpu, step_cell = r.cpu(), cell.cpu()
        for w in range(1, self.W):
            self.inqs[w].put(('pass1', rcpu, born, single, step_cell))
        e_node = torch.zeros(n, dtype=torch.float64, device=r.device)
        q_raw = torch.zeros(n, dtype=torch.float64, device=r.device)
        o_l, e_l, q_l = self._tl.pass1(r, born, single)
        for o, e, q in zip(o_l, e_l, q_l):
            e_node[o] = e; q_raw[o] = q
        for _ in range(1, self.W):
            _, rank, (o, e, q), dt = self._get('pass1')
            o = o.to(r.device); e_node[o] = e.to(r.device); q_raw[o] = q.to(r.device); self._wt[f'p1_{rank}'] = round(dt, 3)
        tick('pass1')
        from erstream.solvers.lr_global import long_range_global
        if self._rank_profile is not None:
            long_range_global = self._rank_profile.wrap('long_range', long_range_global)
        lr = long_range_global(r, cell, q_raw, r.device, torch.float64, total_charge=self.total_charge,
                                term=self.term, charge_filter=self.engine.trained_charge_filter,
                                compute_virial=self.compute_virial)
        tick('long_range')
        dq = lr['dE_dq']; dqc = dq.cpu()
        for w in range(1, self.W):
            self.inqs[w].put(('pass2', dqc, self.compute_virial))
        force = lr['force_long_range'].clone()
        idx_l, f_l, local = self._tl.pass2(dq, self.compute_virial, force_out=force)
        pieces = [tuple(torch.cat(x) for x in local)] if born else None
        if self.compute_virial:
            lr['virial'] = self._tl.virial + lr['virial_long_range']
        for idx, f in zip(idx_l, f_l):
            force.index_add_(0, idx, f)
        for _ in range(1, self.W):
            _, rank, res, dt = self._get('pass2')
            idx, f = res[0], res[1]
            force.index_add_(0, idx.to(r.device), f.to(r.device)); self._wt[f'p2_{rank}'] = round(dt, 3)
            if born:
                pieces.append(tuple(x.to(r.device) for x in res[3 if self.compute_virial else 2]))
            if self.compute_virial:
                lr['virial'] += res[2].to(r.device)
        bec = None
        if born:
            from erstream.core.born import assemble
            bec = assemble(n, lr['charge'], *(torch.cat([p[k] for p in pieces]) for k in range(4)))
        tick('pass2')
        return self._finish(t0, times, n, e_node, q_raw, lr, force, bec)


class _DistPMEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, coord, charge, cell, term):
        from erstream.solvers.dist_pme import run_rank, finish
        ev = term.ev
        pos = coord.detach().reshape(-1, 3).to(torch.float64).contiguous()
        q = charge.detach().reshape(-1).to(torch.float64).contiguous()
        c3 = cell.detach().reshape(3, 3).to(torch.float64)
        ev.comm.bcast(q)
        own = torch.cat([t.A[:t.nown] for t in ev._tl.tiles]) if ev._tl.tiles else torch.empty(0, dtype=torch.int64, device=pos.device)
        if ev._rank_profile is not None:
            run_rank = ev._rank_profile.wrap('long_range_distributed', run_rank)
        need_cell = cell.requires_grad
        buf, w = run_rank(ev.comm, pos, q, own, c3, term.alpha, term.mesh, term.order, need_cell)
        if getattr(ev, 'slab_axis', None) is not None:
            from erstream.core.slab import allreduce_moments
            # The distributed PME receives the model charges (no sqrt(C) scaling on this path);
            # the slab moments must use the same charges as SlabTerm.
            ev.term.global_moments = allreduce_moments(ev.comm, pos, q, own, c3, ev.slab_axis)
        energy, dEdR, dEdq = finish(buf[:, 0], buf[:, 1:4], q, c3, term.alpha)
        dc = None
        if need_cell:
            dc = torch.linalg.solve(c3.T, -w - pos.T @ dEdR).reshape(cell.shape)
        ctx.cached = (dEdR, dEdq, dc, coord.shape, charge.shape)
        from erstream.solvers.dist_pme import LAST_TIMES
        ev._pme_times = dict(LAST_TIMES)
        return energy.reshape(charge.shape).to(charge.dtype)

    @staticmethod
    def backward(ctx, g):
        dEdR, dEdq, dc, cshape, qshape = ctx.cached
        gs = g.reshape(-1)
        if gs.numel() > 1 and bool((gs.max() != gs.min()).item()):
            raise RuntimeError('distributed PME: only a uniform cotangent (gradient of the summed energy) is supported')
        sc = gs[0]
        return (dEdR * sc).reshape(cshape), (dEdq * sc).reshape(qshape), None if dc is None else dc * sc, None


class DistPMETerm(torch.nn.Module):
    """Long-range term ((1,N,3), (1,N), (1,3,3) -> per-atom energy) whose PME runs on every GPU (NCCL path only).
    Rank 0 broadcasts the projected charges; the workers join through the PME parameters of the step message."""

    def __init__(self, ev, mesh, alpha, order):
        super().__init__()
        self.ev, self.mesh, self.alpha, self.order = ev, tuple(int(m) for m in mesh), float(alpha), int(order)

    def forward(self, coord, charge, cell):
        return _DistPMEFn.apply(coord, charge, cell, self)


def install_dist_pme(ev, mesh, alpha, order):
    """Make mace_er's PME term use the distributed solve for evaluator `ev` (rank 0 of the NCCL path).

    Returns a replacement for mace_er.lr.term.pme_reciprocal_space with the same signature;
    the evaluator wrapper scopes installation to one force call. The term's own scaling (Coulomb constant) and charge handling stay in place. The workers join through the PME
    parameters of the step message (ev.dist_pme)."""
    import types
    ev.dist_pme = (tuple(int(m) for m in mesh), float(alpha), int(order))
    spec = types.SimpleNamespace(ev=ev, mesh=ev.dist_pme[0], alpha=ev.dist_pme[1], order=ev.dist_pme[2])

    def dist_pme_reciprocal_space(positions, charges, cell, alpha=None, mesh_dimensions=None, mesh_spacing=None,
                                  spline_order=None, batch_idx=None, k_vectors=None, k_squared=None,
                                  energy_reduction="atom", **kw):
        if energy_reduction != "atom":
            raise ValueError('distributed PME returns per-atom energies only')
        if tuple(int(m) for m in mesh_dimensions) != spec.mesh or int(spline_order) != spec.order or abs(float(alpha) - spec.alpha) > 1e-12:
            raise ValueError(f'distributed PME set up for mesh {spec.mesh}, order {spec.order}, alpha {spec.alpha}; '
                             f'called with {mesh_dimensions}, {spline_order}, {alpha}')
        if cell.reshape(-1, 3, 3).shape[0] != 1:
            raise ValueError('distributed PME: one system per call')
        return _DistPMEFn.apply(positions, charges, cell, spec)

    return dist_pme_reciprocal_space

