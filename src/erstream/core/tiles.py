# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Tile-local compact candidate edges and the per-rank tile work shared by the tiled MACE-ER evaluators.

No rank ever holds a full-system edge list. On a neighbour-list rebuild each rank builds an O(N) cell list of all
atoms (cell size rc + skin) and, for each of its own tiles, grows the halo by graph hops directly from the cell list:
depth 0 = owners, depth k+1 = new sources of the candidate edges whose destination is at depth k (k < hops). Only
these edges (destination depth <= hops - 1) are produced, which are exactly the edges the tile keeps, so owner outputs
are exact (same statement as the HEAD _subgraph on the full list). Per tile it stores
    A      (M,)    int64 global atom ids, ordered by depth (owners first)
    I      (M, 3)  int8 image of each node (periodic Born tiles, nodes = (atom, image)); None otherwise
    s, d   (E,)    int32 local source / destination (destination non-decreasing, hence grouped by depth)
    img    (E, 3)  int8 integer image of the edge: v = r[A[s]] - r[A[d]] + img @ cell; None for isolated systems
    depth  list    number of nodes per depth 0..hops
Every step the candidate (rc + skin) edges are filtered at rc exactly; rebuilds follow the usual skin/2 rule.
Depth ordering makes the nodes needed by interaction layer t (depth <= T - t) a prefix of the node list and their
incoming edges a prefix of the edge list, which the owner-pruned forward (erstream.core.prune) uses.
"""
from contextlib import nullcontext
import itertools
import math
import time
import torch

from erstream.core.born import tile_pair, unrolled_tile
from erstream.core.prune import TileForward
import os as _os

#: Shape buckets (on by default; ERS_PAD=0 switches them off): each depth group of a tile graph (owners, hop 1, ..., hop T) is padded to a multiple of
#: PAD_NODES nodes, and the incoming edges of each group to a multiple of PAD_EDGES, so every tensor shape the model
#: sees (whole graph or the owner-pruned layer prefixes) repeats across steps and rebuilds and the tuned
#: cuEquivariance kernels are reused. Dummy nodes carry the first atom type and are appended at the end of their group;
#: dummy edges are self-loops on dummy nodes with a length beyond the cutoff. No real node receives a message from a
#: dummy, real owners stay first, and outputs are read for real owners only, so results are unchanged.
PAD_NODES = int(_os.environ.get('ERS_PAD_NODES', '1024')) if _os.environ.get('ERS_PAD', '1') != '0' else 0
PAD_EDGES = int(_os.environ.get('ERS_PAD_EDGES', '16384'))


def _up(n, b):
    return -(-n // b) * b


def pad_graph(nt, s, d, vec, depth, hops, rc, *, buckets=None, tile_key=0, metadata=None):
    """Padded (nt, s, d, vec, depth). s, d are local int64 indices with d non-decreasing (grouped by depth)."""
    dev = nt.device
    c = list(depth)
    C = [(buckets.size((tile_key,'n',g),cg+(g<hops),PAD_NODES) if buckets else _up(cg+(g<hops),PAD_NODES))
         if cg or g<hops else 0 for g,cg in enumerate(c)]
    start = [0]
    for cg in c[:-1]:
        start.append(start[-1] + cg)
    nstart = [0]
    for Cg in C[:-1]:
        nstart.append(nstart[-1] + Cg)
    bounds = torch.tensor(start[1:], device=dev)
    shift = torch.tensor([nstart[g] - start[g] for g in range(len(c))], device=dev)
    remap = lambda x: x + shift[torch.bucketize(x, bounds, right=True)]
    s, d = remap(s), remap(d)
    nts, ss, ds, vs = [], [], [], []
    far_dir = torch.zeros(1, 3, dtype=vec.dtype, device=dev); far_dir[0, 0] = 2.0 * rc
    if metadata is not None and 'edge_starts' in metadata:
        edge_starts = metadata['edge_starts']
    else:
        edge_starts = torch.searchsorted(d, torch.tensor(nstart + [nstart[-1] + C[-1]], device=dev)).tolist()
        if metadata is not None:
            metadata['edge_starts'] = edge_starts
    edge_counts = []
    for g in range(len(c)):
        nts.append(nt[start[g]:start[g] + c[g]])
        nts.append(torch.zeros(C[g] - c[g], dtype=nt.dtype, device=dev))
        a, b = edge_starts[g], edge_starts[g + 1]
        if g < hops:
            target = buckets.size((tile_key,'e',g),b-a+1,PAD_EDGES) if buckets else _up(b-a+1,PAD_EDGES)
            edge_counts.append(target)
            k = target-(b-a)
            dummy = nstart[g] + c[g] + torch.arange(k, device=dev) % (C[g] - c[g])
            dummy = torch.sort(dummy).values
            ss += [s[a:b], dummy]; ds += [d[a:b], dummy]; vs += [vec[a:b], far_dir.expand(k, 3)]
        else:
            ss.append(s[a:b]); ds.append(d[a:b]); vs.append(vec[a:b])
    if metadata is not None:
        metadata['prune_edges'] = [sum(edge_counts[:hops-i]) for i in range(hops)]
    return torch.cat(nts), torch.cat(ss), torch.cat(ds), torch.cat(vs), C

_OFFS = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
CHUNK = 1 << 24                 # candidate pairs examined per vectorised batch (bounds transient memory)


def _edge_allocation_size(counts, periodic):
    """Exact host sum avoids int64 prefix-sum wrap before allocation.

    Includes source/receiver int64 arrays and periodic image triples. No
    heuristic capacity limit: actual allocations may raise torch.OutOfMemoryError.
    """
    rows = counts.tolist()
    if any(n < 0 for n in rows):
        raise OverflowError('negative/overflowed neighbour count')
    total = sum(rows)
    bytes_per_edge = 40 if periodic else 16
    if total > torch.iinfo(torch.int64).max // bytes_per_edge:
        raise OverflowError('edge array storage exceeds int64 address range')
    return total


class CellList:
    """Cell list of all atoms at cutoff rc (isolated: hashed cells; periodic: cells of the wrapped cell, triclinic).

    query(idx) returns every directed pair (j -> i) with i in idx and |r_j + n @ cell - r_i| < rc, excluding the
    zero-image self pair, as (j, i, n) with n the integer image in raw (unwrapped) coordinates (None if isolated).
    Pairs come out grouped by receiver in the order of idx.
    """

    def __init__(self, r, rc, cell=None, *, topology_backend="auto", query_rows=1024):
        if topology_backend not in ('auto', 'torch', 'triton'):
            raise ValueError('unknown topology_backend')
        if r.dtype != torch.float64 or (cell is not None and cell.dtype != torch.float64):
            raise TypeError('topology requires FP64 coordinates and cell')
        if query_rows < 1:
            raise ValueError('query_rows must be positive')
        import importlib.util
        interpreter = _os.environ.get('TRITON_INTERPRET') == '1'
        orthogonal = cell is None or torch.equal(cell, torch.diag(torch.diag(cell)))
        gate = orthogonal and (r.is_cuda or interpreter) and importlib.util.find_spec('triton') is not None
        if topology_backend == 'triton' and not gate:
            raise ValueError('triton topology requires CUDA (or interpreter) and an orthorhombic/open cell')
        self.backend = 'triton' if gate and (topology_backend == 'triton' or (topology_backend == 'auto' and r.is_cuda)) else 'torch'
        self.query_rows = query_rows
        cell = cell.contiguous() if cell is not None else None
        self.rc, self.rc2, self.cell = float(rc), float(rc) ** 2, cell
        dev = r.device
        if not math.isfinite(rc) or rc <= 0 or not bool(torch.isfinite(r).all()):
            raise ValueError('finite coordinates and positive finite cutoff required')
        if cell is not None and (not bool(torch.isfinite(cell).all()) or float(torch.det(cell)) == 0):
            raise ValueError('finite nonsingular cell required')
        offsets = _OFFS
        if not len(r):
            raise ValueError('cell list requires at least one atom')
        if cell is None:
            if bool((torch.abs(r / rc) > 2**60).any()):
                raise OverflowError('open bin coordinate exceeds safe int64 range')
            c = torch.floor(r / rc).to(torch.int64)
            c = c - (c.min(0).values - 1)
            self.nb = c.max(0).values + 2
            self.x = r.contiguous()
            self.k = None
        else:
            frac = r @ torch.linalg.inv(cell)
            if bool((torch.abs(frac) > 2**60).any()):
                raise OverflowError('periodic image exceeds safe int64 range')
            k = torch.floor(frac)
            w = frac - k
            vol = torch.abs(torch.det(cell))
            heights = vol / torch.linalg.norm(torch.cross(cell[[1, 2, 0]], cell[[2, 0, 1]], dim=1), dim=1)
            nb = torch.floor(heights / rc).to(torch.int64).clamp_min(1)
            radius = torch.ceil(rc * nb / heights).to(torch.int64).tolist()
            if math.prod(2*v+1 for v in radius) > torch.iinfo(torch.int64).max // 24:
                raise OverflowError('periodic image slot storage exceeds int64')
            offsets = list(itertools.product(*(range(-v, v + 1) for v in radius)))
            c = torch.minimum(torch.floor(w * nb).to(torch.int64), nb - 1)
            self.nb = nb
            self.x = w @ cell                                   # wrapped Cartesian positions
            self.k = k.to(torch.int64)
        if math.prod(int(v) for v in self.nb) > torch.iinfo(torch.int64).max:
            raise OverflowError('cell key exceeds int64')
        if self.k is not None and bool((self.k.abs() > 2**60).any()):
            raise OverflowError('image exceeds safe int64 range')
        key = self._key(c)
        self.order = torch.argsort(key)
        self.uniq, self.counts = torch.unique_consecutive(key[self.order], return_counts=True)
        del key
        self.starts = torch.cumsum(self.counts, 0) - self.counts
        self.offs = torch.tensor(offsets, dtype=torch.int64, device=dev)
        # Per-atom cell coordinates and images are small integers: store them in int32 (exact; every use
        # widens them against int64 operands), halving the cell list's integer storage.
        self.c = c.to(torch.int32) if int(self.nb.max()) < 2**31 else c
        if self.k is not None and bool((self.k.abs() < 2**31).all()):
            self.k = self.k.to(torch.int32)

    def _key(self, c):
        return (c[..., 0] * self.nb[1] + c[..., 1]) * self.nb[2] + c[..., 2]

    def query(self, idx):
        # Preserve v0.2 Torch traversal, batching and allocation policy. Row
        # batching below bounds Triton launch metadata, never the edge count.
        if self.backend == 'torch':
            return self._query(idx)
        idx = idx.to(dtype=torch.int64).contiguous()
        chunks = [self._query(idx[a:a+self.query_rows]) for a in range(0, len(idx), self.query_rows)]
        if not chunks:
            e = idx.new_empty(0)
            return e, e, None if self.cell is None else idx.new_empty((0, 3))
        return (torch.cat([c[0] for c in chunks]), torch.cat([c[1] for c in chunks]),
                None if self.cell is None else torch.cat([c[2] for c in chunks]))

    def _query(self, idx):
        dev = idx.device
        nc = self.c[idx][:, None, :] + self.offs[None]                     # (Q, 27, 3)
        if self.cell is not None:
            wrap = torch.div(nc, self.nb, rounding_mode='floor')            # -1, 0, +1 cell crossing
            nc = nc - wrap * self.nb
        nk = self._key(nc).reshape(-1)
        pos = torch.searchsorted(self.uniq, nk).clamp_max(len(self.uniq) - 1)
        found = self.uniq[pos] == nk
        ct = torch.where(found, self.counts[pos], torch.zeros_like(pos))
        st = self.starts[pos]
        if self.backend == 'triton':
            from erstream.core.topology_triton import query_kernel
            q, slots = len(idx), len(self.offs)
            counts = torch.empty(q, dtype=torch.int64, device=dev)
            dummy = counts
            args = (self.x, self.k if self.k is not None else dummy,
                    self.cell if self.cell is not None else dummy, self.order, idx, st, ct,
                    wrap if self.cell is not None else dummy, counts)
            if not 0 < q <= 2**31 - 1:
                raise OverflowError('Triton query grid exceeds CUDA grid.x range')
            launch_context = torch.cuda.device(dev) if dev.type == 'cuda' else nullcontext()
            with launch_context:
                query_kernel[(q,)](*args, dummy, dummy, dummy, SLOTS=slots, RC2=self.rc2,
                                   PERIODIC=self.cell is not None, COUNT_ONLY=True, BLOCK=128, enable_fp_fusion=False)
            total = _edge_allocation_size(counts, self.cell is not None)
            offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
            j = torch.empty(total, dtype=torch.int64, device=dev)
            # Actual allocator capacity, including reclaimable cache, decides
            # admission. Do not reject using a fixed edge count or free-memory
            # snapshot; torch.empty reports a genuine OOM when needed.
            images = torch.empty((total, 3), dtype=torch.int64, device=dev) if self.cell is not None else dummy
            launch_context = torch.cuda.device(dev) if dev.type == 'cuda' else nullcontext()
            with launch_context:
                query_kernel[(q,)](*args, offsets, j, images, SLOTS=slots, RC2=self.rc2,
                                   PERIODIC=self.cell is not None, COUNT_ONLY=False, BLOCK=128, enable_fp_fusion=False)
            return j, torch.repeat_interleave(idx, counts), images if self.cell is not None else None
        cum = torch.cumsum(ct, 0)
        total = int(cum[-1]) if len(cum) else 0
        js, is_, ns = [], [], []
        if total == 0:
            e = torch.empty(0, dtype=torch.int64, device=dev)
            return e, e, (None if self.cell is None else torch.empty(0, 3, dtype=torch.int64, device=dev))
        # batches of whole (receiver, offset) slots with <= ~CHUNK candidates; output stays grouped by receiver
        b = torch.searchsorted(cum, torch.arange(1, (total + CHUNK - 1) // CHUNK, device=dev, dtype=cum.dtype) * CHUNK,
                               right=True).tolist()
        bounds = sorted(set([0] + b + [len(ct)]))
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            c_ = ct[lo:hi]
            slot = torch.repeat_interleave(torch.arange(lo, hi, device=dev), c_)
            first = torch.repeat_interleave(torch.cumsum(c_, 0) - c_, c_)
            off = torch.arange(len(slot), device=dev) - first
            j = self.order[st[slot] + off]
            i = idx[torch.div(slot, len(self.offs), rounding_mode='floor')]
            if self.cell is None:
                dv = self.x[j] - self.x[i]
                keep = ((dv * dv).sum(1) < self.rc2) & (j != i)
                js.append(j[keep]); is_.append(i[keep])
            else:
                n_w = wrap.reshape(-1, 3)[slot]
                dv = self.x[j] + n_w.to(self.x.dtype) @ self.cell - self.x[i]
                keep = ((dv * dv).sum(1) < self.rc2) & ~((j == i) & (n_w == 0).all(1))
                j, i, n_w = j[keep], i[keep], n_w[keep]
                js.append(j); is_.append(i); ns.append(n_w + self.k[i] - self.k[j])
            del slot, first, off, dv, keep
        return torch.cat(js), torch.cat(is_), (torch.cat(ns) if ns else None)


def _small_int(x):
    """int8 if every value fits, else int16 / int32 (images of far-unwrapped coordinates)."""
    m = max(abs(int(x.min())), abs(int(x.max()))) if x.numel() else 0
    return x.to(torch.int8 if m < 128 else torch.int16 if m < 32768 else torch.int32 if m < 2**31 else torch.int64)


def _idx_dtype(n):
    return torch.int32 if n < 2 ** 31 else torch.int64


class Tile:
    __slots__ = ('A', 'I', 's', 'd', 'img', 'depth', 'segment_nodes', 'segment_receivers', 'segment_senders', 'stream_key')

    def __init__(self, A, I, s, d, img, depth):
        self.A, self.I, self.s, self.d, self.img, self.depth = A, I, s, d, img, depth

    @property
    def nown(self):
        return self.depth[0]

    def nbytes(self):
        base = sum(int(t.numel() * t.element_size()) for t in (self.A, self.I, self.s, self.d, self.img) if t is not None)
        return base + sum(getattr(self, name).nbytes(include_ids=name != 'segment_nodes') for name in
                          ('segment_nodes', 'segment_receivers', 'segment_senders') if hasattr(self, name))


def build_tile(cl, owners, hops, loc):
    """Depth-ordered tile (quotient graph: one node per atom) from the cell list; loc: (N,) int scratch of -1."""
    dev = owners.device
    loc[owners] = torch.arange(len(owners), device=dev, dtype=loc.dtype)
    nodes, depth = [owners], [len(owners)]
    ss, dd, nn = [], [], []
    count, frontier = len(owners), owners
    for _ in range(hops):
        j, i, n = cl.query(frontier)
        lj = loc[j]
        new = torch.unique(j[lj < 0])
        loc[new] = torch.arange(count, count + len(new), device=dev, dtype=loc.dtype)
        count += len(new)
        ss.append(loc[j]); dd.append(loc[i])
        if n is not None:
            nn.append(n)
        nodes.append(new); depth.append(len(new))
        frontier = new
    A = torch.cat(nodes)
    loc[A] = -1
    it = _idx_dtype(len(A))
    s, d = torch.cat(ss).to(it), torch.cat(dd).to(it)
    img = _small_int(torch.cat(nn)) if nn else None
    return Tile(A, None, s, d, img, depth)


def unroll(t, hops, owner_images=None):
    """Periodic Born tile: nodes are (atom, image) pairs (erstream.core.born.unrolled_tile on the tile-local edges).

    owner_images (n_owners, 3): integer image of each owner (default 0, the raw-coordinate frame).
    """
    img = t.img.to(torch.int64)
    own = torch.arange(t.nown, device=t.A.device)
    A, I, sl, dl, e, nown, depth = unrolled_tile(own, t.s.to(torch.int64), t.d.to(torch.int64), img, hops,
                                                 return_depths=True, owner_images=owner_images)
    it = _idx_dtype(len(A))
    return Tile(t.A[A], _small_int(I), sl.to(it), dl.to(it), _small_int(img[e]), depth)


def subtile(t, k, hops):
    """Depth-ordered sub-tile of tile t with its first k owners (for the prune self-check): same receptive-field
    construction restricted to t's edges, which hold every incoming edge of t's nodes at depth <= hops - 1."""
    dev = t.A.device
    s, d = t.s.to(torch.int64), t.d.to(torch.int64)
    loc = torch.full((len(t.A),), -1, dtype=torch.int64, device=dev)
    own = torch.arange(min(int(k), t.nown), device=dev)
    loc[own] = own
    nodes, depth, es = [own], [len(own)], []
    count, frontier = len(own), own
    for _ in range(hops):
        lo = torch.searchsorted(d, frontier); hi = torch.searchsorted(d, frontier, right=True)
        cnt = hi - lo
        e = torch.repeat_interleave(lo, cnt) + torch.arange(int(cnt.sum()), device=dev) - torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
        new = torch.unique(s[e][loc[s[e]] < 0])
        loc[new] = torch.arange(count, count + len(new), device=dev); count += len(new)
        es.append(e); nodes.append(new); depth.append(len(new)); frontier = new
    e = torch.cat(es); L = torch.cat(nodes)
    it = _idx_dtype(len(L))
    return Tile(t.A[L], None if t.I is None else t.I[L], loc[s[e]].to(it), loc[d[e]].to(it),
                None if t.img is None else t.img[e], depth)


TOPOLOGY_STORAGE = ('stored', 'stream')


class StreamedTiles:
    """Tile sequence whose topology is built on demand (``topology='stream'``).

    Nothing but the owner partition persists between steps. Each iteration builds one tile from a cell list of the
    current positions at the exact cutoff rc (no skin: owners and halo are exact for these positions, and the halo is
    the rc receptive field rather than the rc + skin one), yields it, and drops it, so device memory holds at most one
    tile topology (plus graphs retained by ``response='retain'``). The cell list is built once per force call and
    shared by pass 1 and pass 2 (same positions, same deterministic topology). Owner outputs are the same as with
    stored rc + skin topologies; only node order and padding differ.
    """

    def __init__(self, ts, owners_list, born):
        self.ts, self.owners, self.born = ts, owners_list, bool(born)

    def __len__(self):
        return len(self.owners)

    def __bool__(self):
        return bool(self.owners)

    def build(self, i):
        ts = self.ts
        r = ts.r
        if r is None:
            raise RuntimeError('streamed topology requires the positions of the current pass')
        state = ts._stream_cell
        if state is None or state[0] is not r:
            cl = CellList(r, ts.rc, ts.cell, topology_backend=ts.topology_backend)
            loc = torch.full((len(r),), -1, dtype=_idx_dtype(len(r)), device=r.device)
            state = ts._stream_cell = (r, cl, loc)
        _, cl, loc = state
        t = build_tile(cl, self.owners[i], ts.hops, loc)
        if self.born and ts.cell is not None:
            # Same owner (primary-cell) frame as the stored path: see TileSet.rebuild.
            t = unroll(t, ts.hops, -cl.k[t.A[:t.nown]])
        if ts.pair_schedule == 'one_hop':
            # Same rebuild-time proof as a stored tile, taken for every streamed build: the tile exists only for
            # this pass, so its receiver locality and index bounds are checked here (an id recycled from an
            # earlier tile is overwritten before use, and its stale proof would fail the identity check).
            from erstream.core.pair.first_order import ValidatedTopology
            ts._pair_topologies[id(t)] = ValidatedTopology(t, len(r), ts.hops)
        t.stream_key = i
        key = ts.stream_keys[i]
        ts.tile_keys[id(t)] = key
        ts._step_metadata.pop(id(t), None)          # a recycled id must never reuse another tile's step metadata
        m = ts.metrics[key]
        m.update(nodes=len(t.A), edges=len(t.s))
        ts.stats['peak_tile_nodes'] = max(ts.stats.get('peak_tile_nodes', 0), len(t.A))
        ts.stats['streamed_tile_peak_bytes'] = max(ts.stats.get('streamed_tile_peak_bytes', 0), t.nbytes())
        return t

    def __iter__(self):
        for i in range(len(self.owners)):
            yield self.build(i)


_SYM = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))


class SymmetricOwnerSink:
    """Owner-response (U) accumulator storing the six independent components of a symmetric 3x3 tensor.

    Rotation-invariant raw charges give U[a, b] == U[b, a] exactly (the six-lane pair response copies the same
    row into both positions). Every assigned block is checked; on the first asymmetric block the sink widens to
    full (N, 3, 3) storage, so the result never depends on the assumption. ``add_into(z)`` adds component by
    component, the same elementwise additions as ``z += u``.
    """

    def __init__(self, template, n):
        self.u6 = template.new_zeros(n, 6)
        self.u9 = None

    def __setitem__(self, index, value):
        if self.u9 is None and not torch.equal(value, value.transpose(1, 2)):
            self.u9 = self.u6.new_zeros(len(self.u6), 3, 3)
            for k, (a, b) in enumerate(_SYM):
                self.u9[:, a, b] = self.u6[:, k]
                self.u9[:, b, a] = self.u6[:, k]
            self.u6 = None
        if self.u9 is not None:
            self.u9[index] = value
        else:
            self.u6[index] = torch.stack([value[:, a, b] for a, b in _SYM], dim=1)

    def add_into(self, z):
        if self.u9 is not None:
            z += self.u9
            return
        for k, (a, b) in enumerate(_SYM):
            z[:, a, b] += self.u6[:, k]
            if a != b:
                z[:, b, a] += self.u6[:, k]


class TileSet:
    """Tiles of one rank and its per-step work; identical code on rank 0 and on the workers.

    rebuild(r, cell, skin, owners_list, born): tile-local candidate edges (cell=None: isolated).
    pass1(r, born, single) -> owner (indices, energies, raw charges) lists.
    pass2(dq) -> (node indices, -grad) lists and, with born, (tile atoms, T, owner atoms, U) lists.
    single=True keeps every tile graph from pass 1 (one forward per step); False recomputes in pass 2.
    """

    def __init__(self, eng, rc, hops, prune=False, *, profile=None, topology_backend="auto", tile_grid=None, bucket_policy="legacy", observe_tiles=False, pair_schedule="auto", cuda_graphs=None, topology="stored"):
        if topology not in TOPOLOGY_STORAGE:
            raise ValueError(f'topology must be one of {TOPOLOGY_STORAGE}')
        self.topology = topology
        self._stream_cell = None
        self._step_metadata = {}
        from erstream.core.pair.first_order import select_schedule
        self.pair_schedule = select_schedule(pair_schedule, eng)
        from erstream.core.buckets import Buckets
        self.bucket_state=Buckets(bucket_policy)
        self.grid=tile_grid
        self.observe_tiles=bool(observe_tiles)
        self.metrics={}
        self.tile_keys={}
        self.topology_backend = topology_backend
        self.profile = profile
        self.eng, self.rc, self.rc2, self.hops = eng, float(rc), float(rc) ** 2, int(hops)
        self.fwd = TileForward(eng, self.hops, prune)
        from erstream.core.pair.cuda_graphs import enabled
        if cuda_graphs is not None and type(cuda_graphs) is not bool:
            raise ValueError('cuda_graphs must be bool or None')
        self.cuda_graphs = enabled() if cuda_graphs is None else cuda_graphs
        from erstream.core.pair.kernel_dispatch import configure_tiles
        configure_tiles(self)
        self._cuda_schedule = None
        self._pair_topologies = {}
        self.buckets = bool(getattr(eng, 'padding_is_inert', True))
        self.nt = None; self.tiles = None; self.cell = None; self.subs = None; self.r = None; self.mode = None
        self.stats = {}
        if topology == 'stream':
            self._check_stream()
        from erstream.core.pair.launches import select as select_launches
        prof = profile
        pair = select_launches(self, tile_pair)
        if prof is not None:
            prof.bind(self, {'rebuild': 'topology', 'pass1': 'pass1', 'pass2': 'pass2',
                             '_forward': 'model_forward', '_edges': 'edge_arrays'})
            self._pair = prof.wrap('born_pair', pair)
        else:
            self._pair = pair

    def _check_stream(self):
        reasons = [why for bad, why in (
            (self.pair_schedule not in ('one_hop', 'multi_hop'), 'the one_hop or multi_hop Z*(pair) method'),
            (bool(self.cuda_graphs), 'cuda_graphs=False'),
            (bool(getattr(self, 'segment_sum', False)), 'no segment_sum kernel'),
        ) if bad]
        if reasons:
            raise ValueError('topology=stream requires ' + ', '.join(reasons))

    def _rebuild_stream(self, r, cell, owners_list, born):
        self.tiles = None
        self._pair_topologies = {}
        if self.pair_schedule == 'one_hop':
            from erstream.core.pair.first_order import select_schedule
            select_schedule('one_hop', self.eng)
        self.subs = None
        self.r = None
        self._stream_cell = None
        self.cell = cell
        if self.grid is not None and owners_list:
            from erstream.plan.resource import owner_keys
            keys = owner_keys(owners_list, r, cell, self.grid, getattr(self, 'slab_axis', None))
        else:
            keys = list(range(len(owners_list)))
        previous = self.metrics
        self.stream_keys = list(keys)
        self.tile_keys = {}
        self.metrics = {key: dict(key=key, owners=len(o), nodes=previous.get(key, {}).get('nodes', 0),
                                  edges=previous.get(key, {}).get('edges', 0),
                                  pass1_seconds=previous.get(key, {}).get('pass1_seconds', 0.),
                                  pass2_seconds=previous.get(key, {}).get('pass2_seconds', 0.))
                        for o, key in zip(owners_list, keys)}
        self.stats = dict(tiles=len(owners_list), owners=sum(len(o) for o in owners_list), topo_bytes=0,
                          owner_index_bytes=sum(int(o.numel() * o.element_size()) for o in owners_list),
                          topology='stream', peak_tile_nodes=0, streamed_tile_peak_bytes=0)
        self.tiles = StreamedTiles(self, owners_list, born)

    def rebuild(self, r, cell, skin, owners_list, born):
        if self.topology == 'stream':
            return self._rebuild_stream(r, cell, owners_list, born)
        self.tiles = None
        self._pair_topologies = {}
        self.subs = None
        self.r = None
        def measured(name, fn, *args, **kw):
            return (self.profile.wrap(name, fn) if self.profile else fn)(*args, **kw)
        cl = measured('cell_build', CellList, r, self.rc + skin, cell, topology_backend=self.topology_backend)
        if self.profile:
            cl.query = self.profile.wrap('neighbour_search', cl.query)
        loc = torch.full((len(r),), -1, dtype=torch.int64, device=r.device)
        tiles = []
        for o in owners_list:
            t = measured('tile_build', build_tile, cl, o, self.hops, loc)
            if born and cell is not None:
                # Owners are partitioned by wrapped coordinates; put them in that (primary-cell) frame so the
                # unrolled tile is compact. In the raw frame an owner whose coordinates left the cell sits a
                # box length from its tile: the pair-response cotangents P (positions relative to the owner
                # centroid) then scale with the box, and the FP32 cancellation in T grows with system size.
                t = measured('image_unroll', unroll, t, self.hops, -cl.k[t.A[:t.nown]])
            tiles.append(t)
        del cl, loc
        self.cell = cell
        if self.pair_schedule == 'one_hop':
            from erstream.core.pair.first_order import select_schedule, ValidatedTopology
            select_schedule('one_hop', self.eng)
            self._pair_topologies = {id(t): ValidatedTopology(t, len(r), self.hops) for t in tiles}
        self.tiles = tiles
        from erstream.core.pair.kernel_dispatch import prepare_tiles
        prepare_tiles(self, len(r))
        if self.grid is not None and tiles:
            from erstream.plan.resource import owner_keys
            keys=owner_keys(owners_list,r,cell,self.grid,getattr(self, 'slab_axis', None))
        else:
            keys=list(range(len(tiles)))
        previous=self.metrics
        self.tile_keys={id(t):key for t,key in zip(tiles,keys)}
        self.metrics={key:dict(key=key,owners=t.nown,nodes=len(t.A),edges=len(t.s),
                         pass1_seconds=previous.get(key,{}).get('pass1_seconds',0.),
                         pass2_seconds=previous.get(key,{}).get('pass2_seconds',0.)) for t,key in zip(tiles,keys)}
        self.stats = dict(tiles=len(tiles), tile_nodes=sum(len(t.A) for t in tiles), owners=sum(t.nown for t in tiles),
                          tile_edges=sum(len(t.s) for t in tiles), topo_bytes=sum(t.nbytes() for t in tiles),
                          peak_tile_nodes=max((len(t.A) for t in tiles), default=0))

    def _edges(self, t, r, *, return_keep=False):
        """Edges of tile t within rc at positions r: (local src, local dst) int64 and the per-edge shift (or None)."""
        if self.pair_schedule == 'one_hop' and id(t) in self._pair_topologies:
            self._pair_topologies[id(t)].check(t, self.hops)
        with torch.no_grad():
            s, d = t.s.to(torch.int64), t.d.to(torch.int64)
            rA = r[t.A]
            dv = rA[s] - rA[d]
            shift = None
            if t.img is not None:
                shift = t.img.to(r.dtype) @ self.cell
                dv += shift
            keep = (dv * dv).sum(1) < self.rc2
            s, d = s[keep], d[keep]
            if shift is not None:
                shift = shift[keep]
        return (s, d, shift, keep) if return_keep else (s, d, shift)

    def _forward(self, t, r, grad):
        if self.fwd.state == 'pending':            # prune self-check once, on a small sub-tile (bounded memory)
            st = subtile(t, 2048, self.hops)
            s_, d_, sh_ = self._edges(st, r)
            v_ = r[st.A][s_] - r[st.A][d_]
            self.fwd.verify(self.nt[st.A].long(), s_, d_, v_ if sh_ is None else v_ + sh_, st.depth)
        s, d, shift = self._edges(t, r)
        rs = r[t.A]
        if grad:
            rs = rs.clone().requires_grad_(True)
        vec = rs[s] - rs[d]
        if shift is not None:
            vec = vec + shift
        original_vec = vec
        nt, depth = self.nt[t.A].long(), t.depth
        metadata = self._step_metadata.setdefault(id(t), {})
        if self.buckets and PAD_NODES:  # Same shape buckets for force and periodic/open Born graphs.
            fn = self.profile.wrap('padding', pad_graph) if self.profile else pad_graph
            nt, s, d, vec, depth = fn(nt, s, d, vec, depth, self.hops, self.rc,
                                     buckets=self.bucket_state,tile_key=self.tile_keys.get(id(t),0), metadata=metadata)
        if self.segment_sum:
            from erstream.core.pair.kernel_dispatch import forward
            res = forward(self, nt, s, d, vec, depth, metadata)
        else:
            res = self.fwd(nt, s, d, vec, depth, n_e=metadata.get('prune_edges'))
        n0 = t.nown
        response_vec = original_vec if self.pair_schedule == 'one_hop' else vec
        return rs, response_vec, res['energy'][:n0].double(), (res['charge_raw'][:n0].double()
                if res['charge_raw'] is not None else vec.new_zeros(n0, dtype=torch.float64))

    def _P(self, t, r):
        P = r[t.A]
        if t.I is not None:
            P = P + t.I.to(r.dtype) @ self.cell
        return P - P[:t.nown].mean(0)

    def _start_tile(self):
        if not (self.observe_tiles or self.profile is not None):
            return None
        if self.r.is_cuda:
            torch.cuda.synchronize(self.r.device)
        return time.perf_counter()

    def _end_tile(self,t,phase,start):
        if start is not None:
            if self.r.is_cuda:
                torch.cuda.synchronize(self.r.device)
            self.metrics[self.tile_keys[id(t)]][phase+'_seconds']=time.perf_counter()-start

    def pass1(self, r, born, single):
        if born and not getattr(self.eng, 'has_long_range', True):
            raise ValueError('short-range models do not support Born charges')
        self._step_metadata = {}  # Valid only for this step's positions/cell/cutoff.
        self.bucket_state.begin()
        if self.topology == 'stream':
            self._stream_cell = None
            self.tile_keys = {}
            self._pair_topologies = {}
        self.timings_current=bool(self.observe_tiles or self.profile is not None)
        self.r = r
        out_o, out_e, out_q, subs = [], [], [], []
        self.mode = ('graph' if single else 'recompute', bool(born))
        # The evaluator's own calibration warm-up times tiles; graphs are suspended (eager) only then.
        self._pass_uses_graphs = bool(self.cuda_graphs and not getattr(self, '_graphs_suspended', False))
        if self._pass_uses_graphs:
            from erstream.core.pair.cuda_graphs import GraphSchedule, require_applicable
            require_applicable(self, r, single)
            if self._cuda_schedule is None:
                self._cuda_schedule = GraphSchedule(self)
            return self._cuda_schedule.pass1()
        for t in self.tiles:
            start=self._start_tile()
            if single:
                rs, vec, e, q = self._forward(t, r, True)
                subs.append((t, rs, vec, e, q))
                e, q = e.detach().clone(), q.detach().clone()
            else:
                with torch.no_grad():
                    rs, vec, e, q = self._forward(t, r, False)
                    # Readout slices can own the entire padded node storage.
                    e, q = e.clone(), q.clone()
                    del rs, vec
            self._end_tile(t,'pass1',start)
            # A streamed tile's owner slice would pin its whole halo index array until the scatter.
            out_o.append(t.A[:t.nown].clone() if self.topology == 'stream' else t.A[:t.nown])
            out_e.append(e); out_q.append(q)
            del t  # release before the next (possibly streamed) tile is built
        self.subs = subs
        return out_o, out_e, out_q

    def pass2(self, dq, compute_virial=False, *, force_out=None, born_out=None):
        if getattr(self, '_pass_uses_graphs', False):
            return self._cuda_schedule.pass2(dq, compute_virial, force_out=force_out, born_out=born_out)
        (kind, born), subs, r = self.mode, self.subs, self.r
        self.subs = None
        idx_l, f_l, bp = [], [], ([], [], [], [])
        self.virial = torch.zeros(3, 3, dtype=torch.float64, device=r.device) if compute_virial else None

        def finish(t, rs, vec, e, q):
            own = t.A[:t.nown]
            if born:
                if self.pair_schedule == 'one_hop':
                    from erstream.core.pair.first_order import tile_pair as first_order_pair
                    pair = self.profile.wrap('born_pair', first_order_pair) if self.profile else first_order_pair
                    T, U = pair(self, t, q, rs, vec, r)
                else:
                    P = self._P(t, r)
                    T, U = self._pair(q, rs, vec, P, P[:t.nown])
                if born_out is None:
                    bp[0].append(t.A); bp[1].append(T); bp[2].append(own); bp[3].append(U)
                else:
                    from erstream.core.pair.kernel_dispatch import add_tile
                    add_tile(self, born_out[0], T, t)
                    born_out[1][own] = U
                    if getattr(self, 'release_pair_outputs', False):
                        del T, U
                        if self.pair_schedule == 'multi_hop':
                            del P
            loss = e.sum() if dq is None else e.sum() + (q * dq[own]).sum()
            if compute_virial:
                g, gv = torch.autograd.grad(loss, (rs, vec))
                w = -vec.detach().double().T @ gv.detach().double()
                self.virial += 0.5 * (w + w.T)
            else:
                g, = torch.autograd.grad(loss, rs)
            if force_out is None:
                idx_l.append(t.A); f_l.append(-g)
            else:
                # Same tile and accumulation order as the list consumer, but
                # release each halo gradient before constructing the next tile.
                from erstream.core.pair.kernel_dispatch import add_tile
                add_tile(self, force_out, -g, t)

        if kind == 'graph':
            for i in range(len(subs)):
                item = subs[i]
                subs[i] = None
                start=self._start_tile()
                finish(*item)
                self._end_tile(item[0],'pass2',start)
                del item
            subs.clear()
        else:
            for t in self.tiles:
                start=self._start_tile()
                finish(t, *self._forward(t, r, True))
                self._end_tile(t,'pass2',start)
                del t  # release before the next (possibly streamed) tile is built
        if self.profile is not None:
            self.profile.phases['shape_bucket_changes']=self.bucket_state.step_changes
        self.r = None
        self._stream_cell = None
        return idx_l, f_l, (bp if born else None)

    def pass2_outputs(self, dq, n, *, force_out, base_force=None, compute_virial=False):
        """Pass 2 straight into the caller's (N, 3) force array and a contiguous (N, 3, 3) T + U array.

        Same accumulation order as ``pass2_buffer`` (base force first, tile contributions, then U after every T),
        without the (N, 12) staging buffer; U is stored as six components when it is symmetric. The
        Born path only."""
        if self.mode[1] is False:
            raise ValueError('pass2_outputs supports the Born path only')
        force_out.zero_()
        if base_force is not None:
            force_out += base_force
        base_force = None
        z = force_out.new_zeros(n, 3, 3)
        u = SymmetricOwnerSink(force_out, n)
        self.pass2(dq, compute_virial, force_out=force_out, born_out=(z, u))
        u.add_into(z)
        return z

    def pass2_buffer(self, dq, n, *, base_force=None, compute_virial=False):
        """Stream tile outputs into only O(N) force/Born rank accumulators.

        T and U stay separate until all tile T contributions have been added,
        preserving the previous scatter's T-then-U arithmetic order. Owners are
        disjoint, so U has exactly one contribution per owned atom.
        """
        born = self.mode[1]
        template = self.r if dq is None else dq
        buf = template.new_zeros(n, 12 if born else 3)
        if base_force is not None:
            buf[:,:3] += base_force
        base_force = None  # drop this frame's reference before the tile passes
        u = dq.new_zeros(n,3,3) if born else None
        z = buf[:,3:].view(n,3,3) if born else None
        self.pass2(dq,compute_virial,force_out=buf[:,:3],born_out=(z,u) if born else None)
        if born:
            z += u
        return buf

    def info(self):
        metrics=[dict(m,seconds=m['pass1_seconds']+m['pass2_seconds']) for m in self.metrics.values()]
        return dict(self.stats, prune=self.fwd.report(),tile_metrics=metrics,
                    cuda_graph_cache=dict(self._cuda_schedule.cache.stats) if self._cuda_schedule else None,
                    observed_tile_seconds=sum(m['seconds'] for m in metrics),
                    timings_current=getattr(self,'timings_current',False),
                    bucket_policy=self.bucket_state.policy,bucket_changes_step=self.bucket_state.step_changes,
                    bucket_changes_total=self.bucket_state.changes)
