# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Periodic support for the two-hop tiled evaluator (general MACE-ER checkpoints, PME from the checkpoint).

The evaluators build tile-local compact candidate edges (erstream.core.tiles); build_edges_pbc, unrolled_topology,
pass2_born, pass1_unrolled_graph and born_backward below are the full-list helpers of the earlier code, kept for
references and external callers.

Edges carry integer image shifts: edge_vec = r_src - r_dst + n @ cell (MACE engine convention). Every atom is one
node; periodic images enter only through the edge shifts, which is exact because node features of a periodic
system are image invariant. The halo is the exact receptive field built by graph hops over the periodic edge list.
"""
import time

import torch

from erstream.core.tiled import TiledIsolated


def build_edges_pbc(r, cell, rc):
    """Directed pairs (src, dst, n) with |r_src + n@cell - r_dst| < rc, any triclinic cell with all heights >= 3 rc."""
    inv = torch.linalg.inv(cell)
    frac = r @ inv
    k = torch.floor(frac)
    w = frac - k                                         # wrapped fractional coordinates in [0, 1)
    vol = torch.abs(torch.det(cell))
    heights = vol / torch.linalg.norm(torch.cross(cell[[1, 2, 0]], cell[[2, 0, 1]], dim=1), dim=1)
    nb = torch.floor(heights / rc).to(torch.int64)
    if bool((nb < 3).any()):
        raise ValueError(f'cell heights {heights.tolist()} need >= 3 x rc = {3 * rc}')
    c = torch.floor(w * nb).to(torch.int64).clamp(max=nb - 1)
    key = (c[:, 0] * nb[1] + c[:, 1]) * nb[2] + c[:, 2]
    order = torch.argsort(key)
    skey = key[order]
    uniq, counts = torch.unique_consecutive(skey, return_counts=True)
    starts = torch.cumsum(counts, 0) - counts
    M = int(counts.max())
    wc = w @ cell                                        # wrapped Cartesian positions
    srcs, dsts, imgs = [], [], []
    rc2 = rc * rc
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                off = torch.tensor([dx, dy, dz], device=r.device)
                nc = c + off
                wrap = torch.div(nc, nb, rounding_mode='floor')          # -1, 0 or +1 image crossing
                ncw = nc - wrap * nb
                nk = (ncw[:, 0] * nb[1] + ncw[:, 1]) * nb[2] + ncw[:, 2]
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
                    n_w = wrap[i].to(r.dtype)                              # image of j's wrapped copy seen from i
                    d = wc[j] + n_w @ cell - wc[i]
                    keep = ((d * d).sum(1) < rc2) & ~((j == i) & (n_w == 0).all(1))
                    j, i, n_w = j[keep], i[keep], n_w[keep]
                    # convert to raw (unwrapped) coordinates: r = (w + k) @ cell
                    srcs.append(j); dsts.append(i); imgs.append(n_w + k[i] - k[j])
    return torch.cat(srcs), torch.cat(dsts), torch.cat(imgs)


def unrolled_topology(owners_list, s_all, d_all, n_all, hops):
    """Per tile: (atoms, images, local src, local dst, edge ids, n_owners) over the (rc + skin) candidate edges."""
    from erstream.core.born import unrolled_tile
    img = torch.round(n_all).to(torch.int64)
    return [unrolled_tile(o, s_all, d_all, img, hops) for o in owners_list]


def pass2_born(eng, nt, r, cell, shift, utopo, dq, rc2):
    """Pass 2 on unrolled (atom, image) tiles: forces and the exact pair Born pieces (see erstream.core.born).

    Owner outputs equal those of the quotient tiles; edge vectors are the same r_src - r_dst + shift.
    Returns lists of (node atoms, -grad) and (node atoms, T), (owner atoms, U).
    """
    from erstream.core.born import tile_pair
    idx_l, f_l, tn_l, t_l, to_l, u_l = [], [], [], [], [], []
    for A, I, sl, dl, e, nown in utopo:
        with torch.no_grad():
            dv = r[A[sl]] - r[A[dl]] + shift[e]
            keep = (dv * dv).sum(1) < rc2
        s, d, es = sl[keep], dl[keep], e[keep]
        rs = r[A].clone().requires_grad_(True)
        vec = rs[s] - rs[d] + shift[es]
        res = eng.forward_graph(nt[A], torch.stack([s, d]), vec)
        own = A[:nown]
        q_own = res['charge_raw'][:nown].double()
        loss = res['energy'][:nown].double().sum() + (q_own * dq[own]).sum()
        P = r[A] + I.to(r.dtype) @ cell
        P = P - P[:nown].mean(0)
        T, U = tile_pair(q_own, rs, vec, P, P[:nown])
        g, = torch.autograd.grad(loss, rs)
        idx_l.append(A); f_l.append(-g); tn_l.append(A); t_l.append(T); to_l.append(own); u_l.append(U)
        del res, loss, rs, vec, q_own, g
    return idx_l, f_l, (tn_l, t_l, to_l, u_l)


def pass1_unrolled_graph(eng, nt, r, shift, utopo, rc2):
    """Single-forward pass 1 on unrolled (atom, image) tiles, keeping each tile graph for born_backward.

    Owner energies/raw charges equal those of the quotient tiles (pass2_born's statement), up to round-off.
    Returns lists (owners, e_own, q_own) and the retained tile states.
    """
    out_o, out_e, out_q, subs = [], [], [], []
    for A, I, sl, dl, e, nown in utopo:
        with torch.no_grad():
            dv = r[A[sl]] - r[A[dl]] + shift[e]
            keep = (dv * dv).sum(1) < rc2
        s, d, es = sl[keep], dl[keep], e[keep]
        rs = r[A].clone().requires_grad_(True)
        vec = rs[s] - rs[d] + shift[es]
        res = eng.forward_graph(nt[A], torch.stack([s, d]), vec)
        e_own = res['energy'][:nown].double(); q_own = res['charge_raw'][:nown].double()
        subs.append((A, I, nown, rs, vec, e_own, q_own))
        out_o.append(A[:nown]); out_e.append(e_own.detach()); out_q.append(q_own.detach())
        del res
    return out_o, out_e, out_q, subs


def born_backward(subs, r, cell, dq):
    """Pass 2 of the single-forward unrolled tiles: forces and pair Born pieces, same formulas as pass2_born."""
    from erstream.core.born import tile_pair
    idx_l, f_l, tn_l, t_l, to_l, u_l = [], [], [], [], [], []
    for A, I, nown, rs, vec, e_own, q_own in subs:
        own = A[:nown]
        loss = e_own.sum() + (q_own * dq[own]).sum()
        P = r[A] + I.to(r.dtype) @ cell
        P = P - P[:nown].mean(0)
        T, U = tile_pair(q_own, rs, vec, P, P[:nown])
        g, = torch.autograd.grad(loss, rs)
        idx_l.append(A); f_l.append(-g); tn_l.append(A); t_l.append(T); to_l.append(own); u_l.append(U)
        del loss, g
    subs.clear()
    return idx_l, f_l, (tn_l, t_l, to_l, u_l)


def balanced_tile_order(order, counts, W):
    """Reorder whole tiles so that the strided split tiles[d::W] gives every device a similar number of owned atoms.

    Tiles are sorted by owned atoms (largest first) and dealt in snake order: round j gives one tile to each device,
    devices 0..W-1 on even rounds and W-1..0 on odd rounds. Position j*W + d of the new list holds the tile of device d
    in round j, so the strided split is unchanged for every caller. A last, partial round goes to devices 0..m-1.
    Tile contents and atom order inside a tile are unchanged; results are identical, only the device of each tile moves."""
    T = len(counts)
    blocks = list(torch.split(order, counts))
    by_size = sorted(range(T), key=lambda i: -counts[i])
    slots = [None] * T
    full = (T // W) * W
    for i, t in enumerate(by_size):
        j, p = divmod(i, W)
        d = p if (j % 2 == 0 or i >= full) else W - 1 - p
        slots[j * W + d] = t
    return torch.cat([blocks[t] for t in slots]), [counts[t] for t in slots]


class MaceTermAdapter(torch.nn.Module):
    """Present a mace_er LongRangeEnergy ((N,3), (N,), cell) as the driver's batched (1,N,3)/(1,N)/(1,3,3) term.

    One fully periodic system with a fixed PME mesh and ERStream's lean PME installed takes a direct path: the
    same per-atom energy ``(0 + E_pme) * k_e`` as LongRangeEnergy.forward, without its per-atom batch/index
    arrays and gathered copies of positions and charges (about 90 B/atom during the solve). Results differ from
    the wrapped term at most in the sign of an exact zero."""
    def __init__(self, term):
        super().__init__(); self.term = term

    def _direct(self, cell):
        t = self.term
        if type(t).__name__ != 'LongRangeEnergy' or getattr(t, 'method', None) != 'pme' or cell.shape[0] != 1:
            return False
        if getattr(t, 'slab_correction', False) or getattr(t, 'mesh_follow_cell', False):
            return False
        if t.pbc is not None and not all(bool(x) for x in t.pbc):
            return False
        dims = getattr(t, 'mesh_dimensions', None)
        if dims is None or any(m is None for m in dims):
            return False
        import mace_er.lr.term as term_module
        from erstream.solvers.lean_pme import lean_pme_reciprocal_space
        return term_module.pme_reciprocal_space is lean_pme_reciprocal_space

    def forward(self, coord, charge, cell):
        positions, charges, cell = coord.reshape(-1, 3), charge.reshape(-1), cell.reshape(-1, 3, 3)
        if not self._direct(cell):
            return self.term(positions, charges, cell)
        from mace_er.units import COULOMB_CONSTANT_EV_A
        from erstream.solvers.lean_pme import lean_pme_reciprocal_space
        t = self.term  # the evaluator refuses degenerate cells before any call (set_cell, construction)
        energy = lean_pme_reciprocal_space(positions, charges, cell, alpha=t.alpha,
                                           mesh_dimensions=tuple(int(m) for m in t.mesh_dimensions),
                                           spline_order=t.spline_order, batch_idx=None, energy_reduction='atom')
        return (energy.to(positions.dtype) + 0.0) * COULOMB_CONSTANT_EV_A


class TiledPeriodic(TiledIsolated):
    """Two-pass two-hop tiled MACE-ER with the checkpoint's periodic long-range term (PME)."""
    def __init__(self, engine, metadata, cell, *, lr_term, **kw):
        kw.setdefault('solver_kwargs', None)
        # mace_er's LongRangeEnergy takes flat (N,3) inputs; the driver passes batched ones.
        # Pass the periodic term to the base class so it never builds the open-boundary solver,
        # which requires the free-space screening constant and would reject other checkpoints.
        lr_term = MaceTermAdapter(lr_term) if type(lr_term).__name__ == 'LongRangeEnergy' else lr_term
        super().__init__(engine, metadata, lr_term=lr_term, **kw)
        self.cell = torch.as_tensor(cell, dtype=torch.float64).clone()
        self.compute_virial = False

    def _remember_build(self, r, cell):
        # Keep unwrapped fractional coordinates: wrapping a caller's positions
        # must either update image labels or rebuild (we conservatively rebuild).
        frac = r @ torch.linalg.inv(cell)
        if getattr(self, 'topology', 'stored') == 'stream' and len(frac):
            # Streamed tiles are rebuilt exactly every pass; the skin test only refreshes the owner partition.
            # Store the reference in FP32 when its rounding error is far below the skin (it is for wrapped or
            # nearly wrapped coordinates), otherwise keep FP64.
            bound = float(frac.abs().max()) * 2.0 ** -23 * float(torch.linalg.vector_norm(cell, dim=1).sum())
            if bound <= 1e-3 * max(self.skin, 1e-3):
                frac = frac.to(torch.float32)
        self._ref = (frac, cell.clone())

    def _need_rebuild(self, r):
        if self._ref is None or self.skin <= 0 or self._topo_born != bool(self.born):
            return True
        cell = self.cell.to(r.device)
        frac0, cell0 = self._ref
        motion = torch.linalg.vector_norm(r - frac0.to(cell.dtype) @ cell, dim=1).max()
        # Relative fractional vectors live inside [-1,1]^3 for a candidate
        # pair. Its eight corners bound ALL strain-induced edge displacements,
        # including shear and pairs crossing the periodic boundary. Using this
        # full relative box in the per-atom skin/2 rule is conservative.
        corners = cell.new_tensor([(x, y, z) for x in (-1, 1)
                                  for y in (-1, 1) for z in (-1, 1)])
        deformation = torch.linalg.vector_norm(corners @ (cell - cell0), dim=1).max()
        # A newly close pair has |fractional component| <= (rc+2*motion)/height.
        # This guard ensures the relative-box bound remains valid even when a
        # backend is used directly with a cell outside the wrapper's tolerance.
        heights = 1 / torch.linalg.vector_norm(torch.linalg.inv(cell), dim=0)
        return bool((motion + deformation > 0.5 * self.skin) |
                    (heights < self.rc + self.skin).any())

    def _tile_order(self, r, cell):
        """Atoms sorted by fractional tile, and the non-zero tile sizes (tiles = torch.split(order, counts))."""
        if getattr(self, 'tile_shape', 'grid') != 'grid':
            # Equal-count owner tiles: the strided split tiles[d::W] already balances owned atoms across devices.
            from erstream.core.tile_shapes import partition
            return partition(self.tile_shape, r, cell, self.owners_per_tile)
        k = torch.tensor(self.k, device=r.device)
        frac = (r @ torch.linalg.inv(cell))
        frac = frac - torch.floor(frac)
        if getattr(self, 'slab_axis', None) is not None:
            from erstream.core.slab import slab_fractional
            frac = slab_fractional(r, cell, self.slab_axis)
        idx = torch.minimum(torch.floor(frac * k).to(torch.int64), k - 1)
        key = (idx[:, 0] * self.k[1] + idx[:, 1]) * self.k[2] + idx[:, 2]
        order = torch.argsort(key)
        counts = [c for c in torch.bincount(key, minlength=self.k[0] * self.k[1] * self.k[2]).tolist() if c]
        W = int(getattr(self, 'W', 1))
        if W > 1:                                   # device d evaluates tiles[d::W]: balance that split
            from erstream.plan.resource import balance_tiles
            tiles = balance_tiles(list(torch.split(order, counts)), r, cell, self.k,
                                  self.hops * (self.rc + self.skin), W,
                                  getattr(self, 'measured_tile_times', None), backend=self)
            order, counts = torch.cat(tiles), [len(t) for t in tiles]
        return order, counts

    def _tiles_frac(self, r, cell):
        order, counts = self._tile_order(r, cell)
        return list(torch.split(order, counts))

    def __call__(self, positions):
        if self._rank_profile is not None:
            from erstream.profiling import begin
            begin(self)
        t0 = time.perf_counter(); times = {}
        def tick(name, t=[time.perf_counter()]):
            if self._rank_profile is not None and positions.is_cuda: torch.cuda.synchronize(positions.device)
            now = time.perf_counter(); times[name] = times.get(name, 0.) + now - t[0]; t[0] = now
        r = positions.detach()
        n = len(r)
        cell = self.cell.to(r.device)
        born = bool(self.born)
        ts = self.tileset()
        if self._need_rebuild(r):
            # tile-local candidate edges (erstream.core.tiles); with born the tiles are unrolled into (atom, image) nodes
            ts.rebuild(r, cell, max(self.skin, 0.), self._tiles_frac(r, cell), born)
            ts.nt = self.node_type
            self._remember_build(r, cell); self._topo_born = born; self.rebuilds += 1
        ts.cell = cell  # Refresh image offsets even while the topology is reused.
        tick('graph')
        e_node = torch.zeros(n, dtype=torch.float64, device=r.device)
        q_raw = torch.zeros(n, dtype=torch.float64, device=r.device)
        for o, e, q in zip(*ts.pass1(r, born, self.single_forward)):
            e_node[o] = e; q_raw[o] = q
        if not getattr(self, 'report_terms', False):
            e_node = e_node.sum()        # the same reduction _finish takes; frees N doubles before the solve
        tick('pass1')
        from erstream.solvers.lr_global import long_range_global
        if getattr(self, 'explicit_pme', False):
            from erstream.core.pair.compact import explicit_pme as long_range_global
        if self._rank_profile is not None:
            long_range_global = self._rank_profile.wrap('long_range', long_range_global)
        from erstream.solvers.lean_pme import chunk_budget
        with chunk_budget(getattr(self, 'pme_chunk_bytes', None)):
            lr = self._no_long_range(r) if not self.has_long_range else long_range_global(r, cell, q_raw, r.device, torch.float64, total_charge=self.total_charge,
                                    term=self.term, charge_filter=self.engine.trained_charge_filter,
                                    compute_virial=self.compute_virial)
        tick('long_range')
        if getattr(self, 'compact_outputs', False):
            from erstream.core.pair.compact import donated_outputs
            force, bec = donated_outputs(ts, lr, n, self.compute_virial)
        else:
            buf, force, bec = self._pass2_outputs(ts, lr, n, born, r.device)
        if self.compute_virial:
            lr['virial'] = ts.virial + lr['virial_long_range']
        tick('pass2')
        if getattr(self, 'report_force_terms', False) and self.has_long_range:
            self._report_sr_force(ts, r, lr)
            tick('report_force_terms')
        return self._finish(t0, times, n, e_node, q_raw, lr, force, bec)

    def _subgraph_shift(self, owners, src, dst, n):
        masks = [torch.zeros(n, dtype=torch.bool, device=src.device)]
        masks[0][owners] = True
        for _ in range(self.hops):
            m = masks[-1].clone(); m[src[masks[-1][dst]]] = True; masks.append(m)
        nodes = torch.nonzero(masks[-1]).flatten()
        remap = torch.full((n,), -1, dtype=torch.int64, device=src.device)
        remap[nodes] = torch.arange(len(nodes), device=src.device)
        esel = torch.nonzero(masks[-2][dst]).flatten()
        return nodes, esel, remap[src[esel]], remap[dst[esel]], remap[owners]
