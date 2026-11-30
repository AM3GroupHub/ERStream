# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Persistent isolated workers; optional retained pass-1 graphs.
One process per GPU: tiles of the two-hop tiled MACE-ER evaluator run in persistent worker processes
(GPUs 1..W-1) while the main process drives GPU 0 (its own tiles + the FFT long range). No shared Python
interpreter lock between GPUs. Numerics per tile are those of TiledIsolated.

comm='queue' (default): positions, dE/dq, topology and tile results move through CPU tensors over queues.
comm='nccl': they move GPU to GPU with torch.distributed/NCCL (erstream.multigpu.comm): sorted positions and dE/dq are
broadcast, owner energies/charges and forces (+ Born pieces) are reduced onto rank 0, and on a neighbour-list
rebuild the permutation, the sorted positions and the tile order are broadcast (N-sized arrays only). One small queue
message per step. Every rank builds the tile-local compact candidate edges of its own tiles (erstream.core.tiles); no rank
holds a full-system edge list. prune=True: owner-pruned interaction layers (erstream.core.prune), reported by tile_info()."""
import time
import torch
import torch.multiprocessing as mp

from erstream.multigpu.protocol import WorkerProtocol, worker_entry

from erstream.core.tiled import TiledIsolated, morton_order
from erstream.core.tiles import TileSet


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
        for a, t in zip(pieces[0], pieces[1]):
            z.index_add_(0, a, t)
        for a, u in zip(pieces[2], pieces[3]):
            z.index_add_(0, a, u)
    return buf


def _peaks(dev):
    return dict(allocated_bytes=torch.cuda.max_memory_allocated(dev),
                reserved_bytes=torch.cuda.max_memory_reserved(dev), alloc_GB=round(torch.cuda.max_memory_allocated(dev) / 1e9, 2), reserved_GB=round(torch.cuda.max_memory_reserved(dev) / 1e9, 2))


def _worker(rank, cfg, inq, outq):
    worker_entry(_worker_impl, rank, cfg, inq, outq)


def _worker_impl(rank, cfg, inq, outq):
    torch.cuda.set_device(cfg['devices'][rank])
    from erstream.profiling import enable
    prof = enable(cfg['devices'][rank])
    if prof is not None:
        prof.bind(inq, {'get': 'control_queue_wait'})
        prof.bind(outq, {'put': 'result_queue_enqueue'})
    scatter = _scatter if prof is None else prof.wrap('scatter_force_born', _scatter)
    comm = None
    try:
        from erstream.models import ModelSpec
        dev = torch.device(cfg['devices'][rank])
        eng, metadata = ModelSpec(**cfg['spec']).load(dev)
        helper = TiledIsolated(eng, metadata, tiles_per_axis=1, solver_kwargs=cfg.get("solver_kwargs"))
    except Exception:
        raise
    ts = TileSet(eng, helper.rc, helper.hops, cfg.get('prune', False), profile=prof, topology_backend=cfg.get('topology_backend', 'auto'), tile_grid=cfg.get('tile_grid'),
                     bucket_policy=cfg.get('bucket_policy','legacy'),observe_tiles=cfg.get('observe_tiles',False), pair_schedule=cfg.get('pair_schedule', 'auto'), cuda_graphs=cfg.get('cuda_graphs'))
    nt_all = None; n = None; pending = []
    if cfg.get('_nccl'):
        outq.put(('loaded', rank))
        from erstream.multigpu.comm import Comm
        comm = Comm(rank, *cfg['_nccl'], device=cfg['devices'][rank], profile=prof)
        if cfg.get('distributed_split'):
            from erstream.solvers.freespace.distributed import install
            install(helper.term.solver, comm)
    outq.put(('ready', rank))
    while True:
        msg = inq.get()
        kind = msg[0]
        try:
            if kind == 'charge_sign':
                helper.reporting_charge_sign = float(msg[1])
                outq.put(('charge_sign', rank, helper.reporting_charge_sign))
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
                helper.set_numbers(msg[1].tolist()); nt_all = helper.node_type.to(dev); n = len(nt_all); continue
            if kind == 'stats':
                outq.put(('stats', rank, _peaks(dev)))
                if msg[1]:
                    torch.cuda.reset_peak_memory_stats(dev)
                continue
            if kind == 'observe_tiles':
                ts.observe_tiles=bool(msg[1]); continue
            if kind == 'info':
                outq.put(('info', rank, ts.info())); continue
            if kind == 'topo':
                _, perm, rp, skin, tiles = msg
                perm = perm.to(dev)
                ts.rebuild(rp.to(dev), None, skin, [t.to(dev) for t in tiles], False); ts.nt = nt_all[perm]
                if prof is not None: prof.sync()
                continue
            if kind == 'topo_nccl':
                _, counts, skin = msg
                perm = comm.bcast(torch.empty(n, dtype=torch.int64, device=dev))
                rp = comm.bcast(torch.empty(n, 3, dtype=torch.float64, device=dev))
                order = comm.bcast(torch.empty(n, dtype=torch.int64, device=dev))
                tiles = list(torch.split(order, counts))
                ts.rebuild(rp, None, skin, tiles[rank::comm.world], False); ts.nt = nt_all[perm]
                del rp, order, tiles; continue
            if kind == 'step_nccl':
                born = bool(msg[1])
                for wk in pending:
                    wk.wait()
                pending = []
                rd = comm.bcast(torch.empty(n, 3, dtype=torch.float64, device=dev))
                o, e, q = ts.pass1(rd, born, cfg.get('single_forward', False))
                eq = torch.zeros(2, n, dtype=torch.float64, device=dev)
                for oo, ee, qq in zip(o, e, q):
                    eq[0, oo] = ee; eq[1, oo] = qq
                pending.append(comm.reduce(eq)); del o, e, q
                # Rank 0 either requests a collective split solve or sends dq
                # after its single-device solve. No eager spinning dq broadcast.
                go = inq.get()
                if go[0] == 'lr_filtered':
                    charge = comm.bcast(torch.empty(n, dtype=torch.float64, device=dev))
                    helper.term.solver.solve(rd, charge)
                    go = inq.get()
                elif go[0] == 'lr':
                    raw = comm.bcast(torch.empty(n, dtype=torch.float64, device=dev))
                    from erstream.solvers.freespace.term import fast_long_range
                    if prof is not None:
                        fast_long_range = prof.wrap('long_range', fast_long_range)
                    fast_long_range(helper.term, rd, raw, go[1])
                    go = inq.get()
                if go[0] == 'stop':
                    comm.broken = True
                    break
                if go[0] != 'dq':
                    raise RuntimeError(f'expected dq, got {go[0]}')
                dq = comm.bcast(torch.empty(n, dtype=torch.float64, device=dev))
                buf = ts.pass2_buffer(dq, n)
                pending.append(comm.reduce(buf)); del buf, eq
                continue
            if kind == 'pass1':
                if prof is not None: prof.sync()
                t0 = time.perf_counter()
                rd = msg[1].to(dev, non_blocking=True)
                born = len(msg) > 2 and bool(msg[2])
                o, e, q = ts.pass1(rd, born, cfg.get('single_forward', False))
                out = (torch.cat(o).cpu(), torch.cat(e).cpu(), torch.cat(q).cpu())
                if prof is not None:
                    prof.sync()
                    prof.phases['queue_pass1_transfer_compute'] = time.perf_counter() - t0
                outq.put(('pass1', rank, out, time.perf_counter() - t0)); continue
            if kind == 'pass2':
                if prof is not None: prof.sync()
                t0 = time.perf_counter()
                dq = msg[1].to(dev, non_blocking=True)
                idx_l, f_l, bp = ts.pass2(dq)
                idx = torch.cat(idx_l); f = torch.cat(f_l)
                payload = (idx.cpu(), f.cpu()) + ((tuple(torch.cat(x).cpu() for x in bp),) if bp is not None else ())
                if prof is not None:
                    prof.sync()
                    prof.phases['queue_pass2_transfer_compute'] = time.perf_counter() - t0
                outq.put(('pass2', rank, payload, time.perf_counter() - t0)); continue
        except Exception:
            raise
    if comm is not None:
        try:
            comm.close()
        except Exception:
            if not comm.broken:
                raise


class ProcTiledIsolated2(WorkerProtocol, TiledIsolated):
    def __init__(self, engine, metadata, *, gpus, cfg, comm='queue', single_forward=False, nccl_timeout_s=900, **kw):
        if not engine.has_long_range:
            raise ValueError('short-range multi-GPU execution is not supported')
        super().__init__(engine, metadata, **kw)
        if comm not in ('queue', 'nccl'):
            raise ValueError(f"comm must be 'queue' or 'nccl', got {comm!r}")
        self.devices = cfg['devices']
        self.W = int(gpus)
        self.comm_mode = comm; self.comm = None
        self.single_forward = bool(single_forward)
        self.distributed_split = comm == 'nccl' and self.W > 1
        cfg = dict(cfg, pair_schedule=self.pair_schedule, cuda_graphs=self.cuda_graphs, topology_backend=self.topology_backend, tile_grid=self.k, bucket_policy=self.bucket_policy, observe_tiles=self.observe_tiles, prune=self.prune, single_forward=self.single_forward,
                   solver_kwargs=kw.get('solver_kwargs'), distributed_split=self.distributed_split)
        ctx = mp.get_context('spawn')
        self.inqs = [ctx.Queue() for _ in range(self.W)]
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
            if self.distributed_split:
                from erstream.solvers.freespace.distributed import install
                install(self.term.solver, self.comm)
            else:
                self.term.solver.devices = [torch.device(d) for d in cfg['devices']]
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
        z = torch.as_tensor(list(numbers))
        for w in range(1, self.W):
            self.inqs[w].put(('numbers', z))

    def gpu_peaks(self, reset=False):
        """Peak memory per GPU: this process on every device (the FFT uses all of them), and each worker on its own GPU."""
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
        out = {'rank0': self.tileset().info()}
        for w in range(1, self.W):
            self.inqs[w].put(('info',))
        for _ in range(1, self.W):
            _, rank, inf = self._get('info'); out[f'rank{rank}'] = inf
        return out

    def __call__(self, positions):
        try:
            self._check_workers()
            return self._call(positions, self.comm is not None)
        except BaseException:
            self._failed()
            raise

    def _call(self, positions, nccl):
        from mace_er.nvalchemi.driver import _long_range_global
        if self._rank_profile is not None:
            _long_range_global = self._rank_profile.wrap('long_range', _long_range_global)
        from erstream.core.born import assemble
        if self._rank_profile is not None:
            from erstream.profiling import begin
            begin(self)
        t0 = time.perf_counter(); times = {}
        def tick(name, t=[time.perf_counter()]):
            if self._rank_profile is not None: torch.cuda.synchronize(self.devices[0])
            now = time.perf_counter(); times[name] = times.get(name, 0.) + now - t[0]; t[0] = now
        r = positions.detach().to(self.devices[0])
        n = len(r)
        born = bool(self.born)
        ts = self.tileset()
        if self._need_rebuild(r):
            perm = morton_order(r) if self.sort else torch.arange(n, device=r.device)
            rp = r[perm]
            tiles = self._tiles(rp)
            skin = max(self.skin, 0.)
            if nccl:
                for w in range(1, self.W):
                    self.inqs[w].put(('topo_nccl', [len(t) for t in tiles], skin))
                self.comm.bcast(perm.contiguous())
                self.comm.bcast(rp.to(torch.float64).contiguous())
                self.comm.bcast(torch.cat(tiles))
            else:
                pc, rc_ = perm.cpu(), rp.cpu()
                for w in range(1, self.W):
                    self.inqs[w].put(('topo', pc, rc_, skin, [t.cpu() for t in tiles[w::self.W]]))
            ts.rebuild(rp, None, skin, tiles[0::self.W], False)
            ts.nt = self.node_type[perm]
            self._ref = (r.clone(), perm); self._topo_born = born; self.rebuilds += 1
        _, perm = self._ref
        inv = torch.empty_like(perm); inv[perm] = torch.arange(n, device=r.device)
        rp = r[perm]
        tick('graph')
        if nccl:
            rp = rp.to(torch.float64).contiguous()
            for w in range(1, self.W):
                self.inqs[w].put(('step_nccl', born))
            self.comm.bcast(rp)
        else:
            rcpu = rp.cpu()
            for w in range(1, self.W):
                self.inqs[w].put(('pass1', rcpu, born))
        o_l, e_l, q_l = ts.pass1(rp, born, self.single_forward)
        if nccl:
            eq = torch.zeros(2, n, dtype=torch.float64, device=r.device)
            for o, e, q in zip(o_l, e_l, q_l):
                eq[0, o] = e; eq[1, o] = q
            del o_l, e_l, q_l
            self.comm.wait(self.comm.reduce(eq), self._check_workers)
            e_node, q_raw = eq[0], eq[1]
        else:
            e_node = torch.zeros(n, dtype=torch.float64, device=r.device)
            q_raw = torch.zeros(n, dtype=torch.float64, device=r.device)
            for o, e, q in zip(o_l, e_l, q_l):
                e_node[o] = e; q_raw[o] = q
            del o_l, e_l, q_l
            for _ in range(1, self.W):
                kind, rank, (o, e, q), dt = self._get('pass1')
                o = o.to(r.device); e_node[o] = e.to(r.device); q_raw[o] = q.to(r.device); self._wt[f'p1_{rank}'] = round(dt, 3)
        tick('pass1')
        if self.notes is not None: self.notes.clear()
        split = self.distributed_split and self.term.solver.chosen_method(n) == 'split'
        charge_filter = self.engine.trained_charge_filter
        if split and charge_filter is None:
            for w in range(1, self.W):
                self.inqs[w].put(('lr', self.total_charge))
            self.comm.bcast(q_raw.contiguous())
        if split and charge_filter is not None:
            from erstream.solvers.freespace.term import fast_long_range
            def broadcast_charge(charge):
                for w in range(1, self.W):
                    self.inqs[w].put(('lr_filtered',))
                self.comm.bcast(charge.contiguous())
            lr = fast_long_range(self.term, rp, q_raw, self.total_charge,
                                 charge_filter=charge_filter, before_solve=broadcast_charge)
        elif getattr(self, 'fast_lr', True) and type(self.term).__name__ == 'FFTIsolatedTerm':
            from erstream.solvers.freespace.term import fast_long_range
            if self._rank_profile is not None:
                fast_long_range = self._rank_profile.wrap('long_range', fast_long_range)
            lr = fast_long_range(self.term, rp, q_raw, self.total_charge,
                                 charge_filter=self.engine.trained_charge_filter)
        else:
            lr = _long_range_global(rp, torch.zeros(3, 3, dtype=torch.float64, device=r.device), q_raw, r.device,
                                    torch.float64, total_charge=self.total_charge, term=self.term,
                                    charge_filter=self.engine.trained_charge_filter)
        tick('long_range')
        dq = lr['dE_dq']
        bec = None
        if nccl:
            dq = dq.detach().to(torch.float64).contiguous()
            for w in range(1, self.W):
                self.inqs[w].put(('dq',))
            self.comm.bcast(dq)
            buf = ts.pass2_buffer(dq, n, base_force=lr['force_long_range'])
            self.comm.wait(self.comm.reduce(buf), self._check_workers)
            force = buf[:, :3].contiguous() if born else buf
            if born:
                bec = buf[:, 3:].reshape(n, 3, 3) * 0.5
                bec += lr['charge'].double()[:, None, None] * torch.eye(3, dtype=torch.float64, device=r.device)
        else:
            dqc = dq.cpu()
            for w in range(1, self.W):
                self.inqs[w].put(('pass2', dqc))
            force = lr['force_long_range'].clone()
            idx_l, f_l, bp = ts.pass2(dq, force_out=force)
            for idx, g in zip(idx_l, f_l):
                force.index_add_(0, idx, g)
            pieces = [tuple(torch.cat(x) for x in bp)] if born else []
            del idx_l, f_l, bp
            for _ in range(1, self.W):
                kind, rank, res, dt = self._get('pass2')
                idx, f = res[0], res[1]
                force.index_add_(0, idx.to(r.device), f.to(r.device)); self._wt[f'p2_{rank}'] = round(dt, 3)
                if born:
                    pieces.append(tuple(x.to(r.device) for x in res[2]))
            if born:
                bec = assemble(n, lr['charge'], *(torch.cat([p[k] for p in pieces]) for k in range(4)))
        tick('pass2')
        return self._finish(t0, times, n, e_node, q_raw, lr, force, bec, inv=inv, devices=self.W, comm=self.comm_mode,
                            workers=dict(self._wt), lr=(self.notes[-1] if self.notes else None))
