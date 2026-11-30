# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Two-pass, two-hop tiled evaluation of an isolated MACE-ER system with the FFT long-range term.

Tiles are built by erstream.core.tiles: tile-local compact candidate edges from a cell list (no full-system edge list),
depth-ordered nodes, optional owner-pruned layers (prune=True, erstream.core.prune). build_edges below is kept for callers
that want a full list (references, diagnostics).

pass 1 (no grad): every owner tile + its graph halo -> node energies and raw latent charges of the owners
global solve    : mace_er _long_range_global (projection/filter as stock) with FFTIsolatedTerm -> E_lr, F_lr, dE/dq_raw
pass 2 (grad)   : every tile again; d/dr [sum_owner e_i + sum_owner (dE/dq_raw)_i q_raw_i] scattered to all tile nodes
The halo is the exact receptive field: hop-k nodes are sources of edges whose destination is in hop-(k-1);
only edges whose destination lies within hops-1 are kept, so owner outputs are exact and no edge is lost.
"""
import time

import torch


def build_edges(r, rc):
    """All directed pairs (src, dst) with |r_src - r_dst| < rc, src != dst; hashed cell list, GPU torch."""
    c = torch.floor(r / rc).to(torch.int64)
    lo = c.min(0).values - 1
    c = c - lo
    D = c.max(0).values + 2
    key = (c[:, 0] * D[1] + c[:, 1]) * D[2] + c[:, 2]
    order = torch.argsort(key)
    skey = key[order]
    uniq, counts = torch.unique_consecutive(skey, return_counts=True)
    starts = torch.cumsum(counts, 0) - counts
    M = int(counts.max())
    n = len(r)
    srcs, dsts = [], []
    me = torch.arange(n, device=r.device)
    rc2 = rc * rc
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                nk = ((c[:, 0] + dx) * D[1] + (c[:, 1] + dy)) * D[2] + (c[:, 2] + dz)
                pos = torch.searchsorted(uniq, nk).clamp_max(len(uniq) - 1)
                found = uniq[pos] == nk
                st = starts[pos]
                ct = torch.where(found, counts[pos], torch.zeros_like(pos))
                for s in range(M):
                    sel = torch.nonzero(ct > s).flatten()
                    if len(sel) == 0:
                        break
                    j = order[st[sel] + s]
                    i = sel
                    d = r[j] - r[i]
                    keep = ((d * d).sum(1) < rc2) & (j != i)
                    srcs.append(j[keep]); dsts.append(i[keep])
    return torch.cat(srcs), torch.cat(dsts)


def _spread10(x):
    x = x & 0x3FF
    x = (x | (x << 16)) & 0x30000FF
    x = (x | (x << 8)) & 0x300F00F
    x = (x | (x << 4)) & 0x30C30C3
    x = (x | (x << 2)) & 0x9249249
    return x


def morton_order(r, cell=4.0):
    """Permutation that sorts atoms along a Z-order curve of `cell`-sized boxes (spatial locality)."""
    c = torch.floor((r - r.min(0).values) / cell).to(torch.int64).clamp(0, 1023)
    key = _spread10(c[:, 0]) | (_spread10(c[:, 1]) << 1) | (_spread10(c[:, 2]) << 2)
    return torch.argsort(key)


class TiledIsolated:
    """prune=True: owner-pruned interaction layers (erstream.core.prune; self-checked, falls back to the stock forward).
    layered=True acts as prune=True."""

    def __init__(self, engine, metadata, *, tiles_per_axis=1, total_charge=0.0, solver_kwargs=None, profile=False,
                 sort=True, skin=1.0, layered=False, prune=False, born=None, charge_sign="auto", efield=None, eps_inf=1.0, topology_backend="auto", single_forward=False, bucket_policy="legacy", observe_tiles=False, lr_term=None, pair_schedule="auto", cuda_graphs=None, topology="stored", tile_shape="grid", owners_per_tile=None):
        from erstream.charge_sign import validate_charge_sign
        self.charge_sign_setting = validate_charge_sign(charge_sign)
        self.has_long_range = bool(getattr(engine, 'has_long_range', True))
        if not self.has_long_range and (born or efield is not None):
            raise ValueError('short-range models do not support Born charges or electric fields')
        if not self.has_long_range and (prune or layered):
            raise ValueError('short-range owner pruning/layered execution is not supported; use prune=False, layered=False')
        from erstream.core.born import check_born
        # BEC is computed only when an external field is applied (as in stock mace_er); `born='pair'` alone is a diagnostic.
        self.efield = None if efield is None else [float(x) for x in efield]
        self.eps_inf = float(eps_inf)
        self.born = check_born('pair' if self.efield is not None else born)
        from erstream.profiling import enable
        self._rank_profile = enable(next(engine.model.parameters()).device)
        self.single_forward = bool(single_forward)
        self.bucket_policy = bucket_policy
        self.observe_tiles = bool(observe_tiles)
        self.topology_backend = topology_backend
        self.topology = topology
        from erstream.core.pair.first_order import select_schedule
        self.pair_schedule = select_schedule(pair_schedule, engine)
        self.cuda_graphs = cuda_graphs
        self.engine = engine
        self.rc = float(engine.get_rcut())
        # older mace_er has no receptive_hops; num_interactions is an upper bound (larger halo, still exact)
        self.hops = int(getattr(engine, 'receptive_hops', None) or engine.num_interactions)
        self.k = tuple(tiles_per_axis) if isinstance(tiles_per_axis, (tuple, list)) else (int(tiles_per_axis),) * 3
        from erstream.core.tile_shapes import validate as validate_shape
        self.owners_per_tile = validate_shape(tile_shape, owners_per_tile)
        self.tile_shape = tile_shape
        if tile_shape != 'grid' and self.owners_per_tile is None:
            raise ValueError(f'tile_shape={tile_shape!r} requires owners_per_tile')
        self.total_charge = float(total_charge)
        self.notes = [] if profile else None
        if not self.has_long_range and lr_term is not None:
            raise ValueError('short-range models cannot use a long-range solver term')
        if lr_term is None and self.has_long_range:
            # Open boundaries: the free-space solver, whose screening constant must match the checkpoint.
            from erstream.solvers.freespace.term import FFTIsolatedTerm
            lr_term = FFTIsolatedTerm(metadata['alpha_inverse_A'], notes=self.notes, **(solver_kwargs or {}))
        self.term = lr_term
        self.lookup = {int(z): i for i, z in enumerate(metadata['atomic_numbers'])}
        self.node_type = None
        self.last = {}
        self.sort, self.skin = bool(sort), float(skin)
        self.prune = bool(prune or layered)
        self.layered = bool(layered)
        if self.layered:
            from erstream.core import layered as _lay
            self._lay = _lay
        self._ref = None          # (reference positions in original order, perm)
        self._ts = None
        self._topo_born = None
        self.rebuilds = 0

    def close(self):
        schedule = getattr(self._ts, '_cuda_schedule', None)
        if schedule is not None:
            schedule.cache.close()
            schedule.failed = True

    def tileset(self):
        if self._ts is None:
            from erstream.core.tiles import TileSet
            self._ts = TileSet(self.engine, self.rc, self.hops, self.prune, profile=self._rank_profile, topology_backend=self.topology_backend, tile_grid=self.tile_key_grid(), bucket_policy=self.bucket_policy, observe_tiles=self.observe_tiles, pair_schedule=self.pair_schedule, cuda_graphs=self.cuda_graphs, topology=self.topology)
        if getattr(self, 'slab_axis', None) is not None:
            self._ts.slab_axis = self.slab_axis
        return self._ts

    def tile_key_grid(self):
        """Grid of the stable spatial tile keys (metrics, balancing); None keys tiles by their ordinal."""
        return self.k if getattr(self, 'tile_shape', 'grid') == 'grid' else None

    def _tiles(self, r):
        if getattr(self, 'tile_shape', 'grid') != 'grid':
            raise ValueError("open boundaries support tile_shape='grid' only")
        if self.k == (1, 1, 1):
            return [torch.arange(len(r), device=r.device)]
        lo = r.min(0).values
        lengths = (r.max(0).values - lo).clamp_min(1e-9)
        k = torch.tensor(self.k, device=r.device)
        idx = torch.floor((r - lo) / lengths * k).to(torch.int64)
        idx = torch.minimum(idx.clamp_min(0), k - 1)
        key = (idx[:, 0] * self.k[1] + idx[:, 1]) * self.k[2] + idx[:, 2]
        order = torch.argsort(key)
        counts = torch.bincount(key, minlength=self.k[0] * self.k[1] * self.k[2]).tolist()
        tiles = [t for t in torch.split(order, counts) if len(t)]
        if getattr(self, 'W', 1) > 1:
            from erstream.plan.resource import balance_tiles
            tiles = balance_tiles(tiles, r, None, self.k, self.hops * (self.rc + self.skin), self.W,
                                  getattr(self, 'measured_tile_times', None), backend=self)
        return tiles

    def _subgraph(self, owners, src, dst, n):
        """Tile subgraph from a full-system edge list."""
        masks = [torch.zeros(n, dtype=torch.bool, device=src.device)]
        masks[0][owners] = True
        for _ in range(self.hops):
            m = masks[-1].clone()
            m[src[masks[-1][dst]]] = True
            masks.append(m)
        nodes = torch.nonzero(masks[-1]).flatten()
        remap = torch.full((n,), -1, dtype=torch.int64, device=src.device)
        remap[nodes] = torch.arange(len(nodes), device=src.device)
        esel = masks[-2][dst]
        s_l, d_l = remap[src[esel]], remap[dst[esel]]
        layer_edges = None
        if self.layered:
            dsel = dst[esel]
            layer_edges = [None] + [torch.nonzero(masks[self.hops - 1 - i][dsel]).flatten() for i in range(1, self.hops)]
        return nodes, s_l, d_l, remap[owners], layer_edges

    def _release_lr_arrays(self, lr):
        """Drop per-atom solver outputs no result needs (only energy-term reporting reads them)."""
        if not getattr(self, 'report_terms', False):
            lr.pop('atom_energy_long_range', None)

    def _pass2_outputs(self, ts, lr, n, born, device):
        """Pass 2 into one (N, 3 [+9]) buffer; force and Z*(pair) are views of it, finished in place.

        The direct long-range force is handed over (and released) unless force terms are reported. Z* is
        0.5 * (T + U) + q I with the arithmetic of the former out-of-place form; off-diagonal components are not
        touched (the former form added an exact zero, which differs only in the sign of an exact zero)."""
        self._release_lr_arrays(lr)
        self._results_owned = True
        target = getattr(self, 'force_target', None)
        if (born and target is not None and hasattr(ts, 'pass2_outputs')
                and tuple(target.shape) == (n, 3) and target.dtype == torch.float64 and target.device == device):
            # Accumulate straight into the caller's force array; Z* gets its own contiguous (N, 3, 3) array.
            bec = ts.pass2_outputs(lr['dE_dq'], n, force_out=target, compute_virial=getattr(self, 'compute_virial', False),
                                   base_force=(lr['force_long_range'] if getattr(self, 'report_force_terms', False)
                                               else lr.pop('force_long_range')))
            bec.mul_(0.5)
            bec.diagonal(dim1=1, dim2=2).add_(lr['charge'].double()[:, None])
            return None, target, bec
        # Handed over without a local reference so pass2_buffer can release it once it is accumulated.
        buf = ts.pass2_buffer(lr['dE_dq'], n, compute_virial=getattr(self, 'compute_virial', False),
                              base_force=(lr['force_long_range'] if getattr(self, 'report_force_terms', False)
                                          else lr.pop('force_long_range')))
        if not born:
            return buf, buf, None
        force = buf[:, :3]
        bec = buf[:, 3:].view(n, 3, 3)
        bec.mul_(0.5)
        bec.diagonal(dim1=1, dim2=2).add_(lr['charge'].double()[:, None])
        return buf, force, bec

    def _need_rebuild(self, r):
        need = self._ref is None or self.skin <= 0 or self._topo_born != bool(self.born)
        if not need:
            need = bool(torch.linalg.norm(r - self._ref[0], dim=1).max() > 0.5 * self.skin)
        return need

    def _finish(self, t0, times, n, e_node, q_raw, lr_out, force, born, inv=None, **extra):
        """Results/last bookkeeping shared by the evaluators; inv maps sorted rows back to the caller's order."""
        energy = e_node.sum() + lr_out['energy_long_range']
        q_raw, charge = q_raw, lr_out['charge']
        if inv is not None:
            force = force[inv]
            q_raw = None if q_raw is None else q_raw[inv]
            charge = None if charge is None else charge[inv]
            born = None if born is None else born[inv]
        energies = torch.stack((energy, e_node.sum(), lr_out['energy_long_range'])).tolist()
        self.results = dict(energy=energies[0], energy_short_range=energies[1],
                            energy_long_range=energies[2], raw_charge=q_raw, charge=charge, dE_dq=lr_out['dE_dq'] if inv is None or lr_out['dE_dq'] is None else lr_out['dE_dq'][inv])
        if getattr(self, 'report_terms', False):
            from erstream.reporting import energy_aliases
            node_lr = lr_out['atom_energy_long_range'] if self.has_long_range else torch.zeros_like(e_node)
            node_sr = e_node if inv is None else e_node[inv]
            node_lr = node_lr if inv is None else node_lr[inv]
            self.results.update(atom_energy_short_range=node_sr, atom_energy_long_range=node_lr,
                                atom_energy=node_sr + node_lr)
            energy_aliases(self.results)
            if getattr(self, 'report_force_terms', False):
                sr = lr_out['force_short_range'] if self.has_long_range else force
                direct = lr_out['force_long_range'] if self.has_long_range else torch.zeros_like(force)
                if inv is not None and self.has_long_range:
                    sr, direct = sr[inv], direct[inv]
                self.results.update(force_short_range=sr, force_long_range=direct,
                                    force_charge_response=force - sr - direct, force_lr_total=force - sr)
        if not self.has_long_range:
            self.results.update(raw_charge=None, charge=None, dE_dq=None)
        if 'virial' in lr_out:
            self.results['virial'] = lr_out['virial']
        if hasattr(self.term, 'solver'):
            self.results['isolated_method'] = self.term.solver.chosen_method(n)
        if born is not None:
            self.results['born'] = born
        # Single-device pass-2 outputs are fresh tensors owned by this call: apply the sign in place.
        owned, self._results_owned = getattr(self, '_results_owned', False), False
        self._charge_sign.apply(self.results, inplace=owned)
        if hasattr(self, "publish_charge_sign"):
            self.publish_charge_sign(self._charge_sign.sign)
        self.results.update(self._charge_sign.metadata())
        if hasattr(self, 'plan_sink'):
            self.plan_sink.update(self._charge_sign.metadata())
        if born is not None:
            born = self.results['born']
            if self.efield is not None:
                from erstream.core.born import apply_field
                force, zc, ff = apply_field(force, born, self.efield, self.eps_inf)
                self.results['born_charge'] = zc; self.results['field_force'] = ff
            else:
                import math
                # eps_inf == 1: the same values; share the (N,3,3) storage instead of a second copy.
                scale = math.sqrt(float(self.eps_inf))
                self.results['born_charge'] = born if scale == 1.0 else born * scale
        from erstream.plan.speed import record_backend
        record_backend(self)
        ts = self._ts.info() if self._ts is not None else {}
        if hasattr(self, 'plan_sink') and ts.get('cuda_graph_cache') is not None:
            self.plan_sink['cuda_graph_cache'] = ts['cuda_graph_cache']
        rank_phases = None
        if self._rank_profile is not None:
            from erstream.profiling import collect
            rank_phases = collect(self, times)
        self.last = dict(atoms=n, rebuilds=self.rebuilds, seconds=times, wall_seconds=time.perf_counter() - t0,
                         tiles=ts.get('tiles'), peak_tile_nodes=ts.get('peak_tile_nodes'), topo=ts, **extra)
        if rank_phases is not None:
            self.last['rank_phases'] = rank_phases
        return energy, force

    def _report_sr_force(self, ts, r, lr):
        """One extra tiled forward/backward; no charge VJP or electrostatic solve."""
        # Reuse topology but release each tile graph immediately. The ordinary
        # pass consumed its graphs; do not retain a second full set of halos.
        previous_mode, previous_r = ts.mode, ts.r
        sr = torch.zeros_like(r)
        ts.mode, ts.r = ('recompute', False), r
        try:
            for tile in ts.tiles:
                rs, vec, energy, charge = ts._forward(tile, r, True)
                grad, = torch.autograd.grad(energy.sum(), rs)
                sr.index_add_(0, tile.A, -grad)
                del rs, vec, energy, charge, grad
        finally:
            ts.mode, ts.r = previous_mode, previous_r
            ts._stream_cell = None
        lr['force_short_range'] = sr

    def _no_long_range(self, r):
        """No solver, charge projection, or electrostatic autograd for SR models."""
        return dict(energy_long_range=r.new_zeros(()), force_long_range=None,
                    dE_dq=None, charge=None, virial_long_range=r.new_zeros(3, 3))

    def __call__(self, positions):
        from mace_er.nvalchemi.driver import _long_range_global
        if self._rank_profile is not None:
            _long_range_global = self._rank_profile.wrap('long_range', _long_range_global)
        if self._rank_profile is not None:
            from erstream.profiling import begin
            begin(self)
        t0 = time.perf_counter()
        r = positions.detach()
        n = len(r)
        times = {}

        def tick(name, t=[time.perf_counter()]):
            if self._rank_profile is not None and positions.is_cuda: torch.cuda.synchronize(positions.device)
            now = time.perf_counter(); times[name] = times.get(name, 0.) + now - t[0]; t[0] = now
        if self.node_type is None or len(self.node_type) != n:
            raise ValueError('call set_numbers() first')
        born = bool(self.born)
        ts = self.tileset()
        # Neighbour list with skin: rebuilt (and the spatial permutation refreshed) only when some atom moved more
        # than skin/2 since the last build; otherwise the stored tile-local rc+skin edges are filtered at rc.
        if self._need_rebuild(r):
            perm = morton_order(r) if self.sort else torch.arange(n, device=r.device)
            rp = r[perm]
            ts.rebuild(rp, None, max(self.skin, 0.), self._tiles(rp), born)
            ts.nt = self.node_type[perm]
            self._ref = (r.clone(), perm); self._topo_born = born
            self.rebuilds += 1
        _, perm = self._ref
        inv = torch.empty_like(perm); inv[perm] = torch.arange(n, device=r.device)
        r = r[perm]
        tick('graph')
        e_node = torch.zeros(n, dtype=torch.float64, device=r.device)
        q_raw = torch.zeros(n, dtype=torch.float64, device=r.device)
        for o, e, q in zip(*ts.pass1(r, born, self.single_forward)):
            e_node[o] = e; q_raw[o] = q
        tick('pass1')
        if self.notes is not None:
            self.notes.clear()
        if not self.has_long_range:
            lr = self._no_long_range(r)
        elif self.engine.trained_charge_filter is None:
            from erstream.solvers.freespace.term import fast_long_range
            if self._rank_profile is not None:
                fast_long_range = self._rank_profile.wrap('long_range', fast_long_range)
            lr = fast_long_range(self.term, r, q_raw, self.total_charge)
        else:
            lr = _long_range_global(r, torch.zeros(3, 3, dtype=torch.float64, device=r.device), q_raw, r.device,
                                    torch.float64, total_charge=self.total_charge, term=self.term,
                                    charge_filter=self.engine.trained_charge_filter)
        tick('long_range')
        want_virial = getattr(self, 'compute_virial', False)
        if getattr(self, 'compact_outputs', False):
            from erstream.core.pair.compact import donated_outputs
            force, bec = donated_outputs(ts, lr, n, want_virial)
        else:
            buf = ts.pass2_buffer(lr['dE_dq'], n, base_force=lr['force_long_range'], compute_virial=want_virial)
            force = buf[:,:3].contiguous() if born else buf
            bec = None
            if born:
                bec = buf[:,3:].reshape(n,3,3)*0.5
                bec += lr['charge'].double()[:,None,None]*torch.eye(3,dtype=torch.float64,device=r.device)
        if want_virial:
            lr['virial'] = ts.virial
        tick('pass2')
        if getattr(self, 'report_force_terms', False) and self.has_long_range:
            self._report_sr_force(ts, r, lr)
            tick('report_force_terms')
        return self._finish(t0, times, n, e_node, q_raw, lr, force, bec, inv=inv,
                            lr=(self.notes[-1] if self.notes else None))

    @property
    def total_charge(self):
        return self._total_charge

    @total_charge.setter
    def total_charge(self, value):
        value = float(value)
        if value != getattr(self, '_total_charge', None):
            self._total_charge = value
            if hasattr(self, '_charge_sign'):
                self._charge_sign.reset(value)
                if hasattr(self, 'plan_sink'):
                    self.plan_sink.update(self._charge_sign.metadata())

    def set_numbers(self, numbers):
        dev = next(self.engine.model.parameters()).device
        self.node_type = torch.tensor([self.lookup[int(z)] for z in numbers], dtype=torch.int64, device=dev)
        if getattr(self, 'topology', 'stored') == 'stream' and len(self.lookup) < 128:
            # Streamed tiles widen the gathered tile types to int64; the per-atom array needs one byte.
            self.node_type = self.node_type.to(torch.int8)
        from erstream.charge_sign import ChargeSign
        self._charge_sign = ChargeSign(self.charge_sign_setting, numbers, self.lookup,
            has_long_range=self.has_long_range, total_charge=self.total_charge)
        self._ref = None          # node types are part of the topology state
