# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Owner partitions of periodic MACE-ER tiles.

A tile is a set of owner atoms; its halo (the exact receptive field) is built from the neighbour graph
afterwards, so the partition changes only which atoms are evaluated together and the order of summation.
Energies, forces, charges, Z*(pair) and stress are the same for every partition up to round-off.

``tile_shape`` selects the partition of the wrapped fractional coordinates:

* ``grid``: regular kx x ky x kz boxes (the planner chooses the grid). Owner counts follow the local density.
* ``morton``: atoms sorted along a Z-order (Morton) curve of physically scaled fractional coordinates,
  cut into tiles of equal owner count.
* ``rcb``: recursive coordinate bisection. Each box is split across its physically longest axis at the
  owner-count quantile, giving box-shaped tiles of equal owner count.

For ``morton`` and ``rcb`` the size knob is ``owners_per_tile``: ``ceil(N / owners_per_tile)`` tiles whose owner
counts differ by at most one. The partitions depend only on positions and the cell, never on the checkpoint or
the device.
"""
import math
import numbers

import torch


TILE_SHAPES = ('grid', 'morton', 'rcb')
MORTON_BITS = 16                      # per axis; 48-bit keys
STATISTICS_MAX_BINS = 1 << 22         # occupancy bins used by the planner's halo estimate
STATISTICS_BATCH_VOXELS = 1 << 24


def validate(tile_shape, owners_per_tile=None, tiles=0):
    """Check the option combination; returns owners_per_tile as int or None."""
    if tile_shape not in TILE_SHAPES:
        raise ValueError(f'tile_shape must be one of {TILE_SHAPES}')
    if tile_shape == 'grid':
        if owners_per_tile is not None:
            raise ValueError("owners_per_tile applies to tile_shape='morton' or 'rcb'; tile_shape='grid' takes tiles")
        return None
    if tiles:
        raise ValueError(f"tile_shape={tile_shape!r} is sized by owners_per_tile (or the planner), not tiles")
    if owners_per_tile is None:
        return None
    if not isinstance(owners_per_tile, numbers.Integral) or isinstance(owners_per_tile, bool) or owners_per_tile < 1:
        raise ValueError('owners_per_tile must be a positive integer')
    return int(owners_per_tile)


def tile_count(n_atoms, owners_per_tile):
    return max(1, min(int(n_atoms), math.ceil(n_atoms / owners_per_tile)))


def equal_counts(n_atoms, tiles):
    """Owner counts of ``tiles`` tiles that differ by at most one (larger tiles first)."""
    base, extra = divmod(int(n_atoms), int(tiles))
    return [base + 1] * extra + [base] * (tiles - extra)


def wrapped_fractional(r, cell):
    frac = r @ torch.linalg.inv(cell)
    return frac - torch.floor(frac)


def heights(cell):
    """Distances between opposite cell faces."""
    return 1 / torch.linalg.vector_norm(torch.linalg.inv(cell), dim=0)


def _spread(x):
    """Insert two zero bits between the low 21 bits of x (int64)."""
    x = x & 0x1fffff
    x = (x | (x << 32)) & 0x1f00000000ffff
    x = (x | (x << 16)) & 0x1f0000ff0000ff
    x = (x | (x << 8)) & 0x100f00f00f00f00f
    x = (x | (x << 4)) & 0x10c30c30c30c30c3
    x = (x | (x << 2)) & 0x1249249249249249
    return x


def morton_order(frac, face_distances, bits=MORTON_BITS):
    """Atom order along the Z-order curve of fractional coordinates scaled to equal physical bin widths."""
    scale = (face_distances / face_distances.max()).to(frac.dtype) * float(1 << bits)
    q = torch.floor(frac * scale).to(torch.int64).clamp_(0, (1 << bits) - 1)
    key = _spread(q[:, 0]) | (_spread(q[:, 1]) << 1) | (_spread(q[:, 2]) << 2)
    return torch.argsort(key, stable=True)


def rcb_order(frac, face_distances, counts):
    """Recursive coordinate bisection: atom order whose consecutive blocks of ``counts`` are boxes.

    A segment holding tiles [a, b) is split across the longest physical side of its box at the owner-count
    boundary of tiles [a, (a+b)//2). Ties in the split coordinate are broken by atom index (stable sorts)."""
    n = frac.shape[0]
    order = torch.arange(n, device=frac.device)
    prefix = [0]
    for c in counts:
        prefix.append(prefix[-1] + c)
    span = face_distances.tolist()
    segments = [(0, len(counts), [0., 0., 0.], [1., 1., 1.])]
    while any(b - a > 1 for a, b, _, _ in segments):
        axes = [max(range(3), key=lambda i: ((hi[i] - lo[i]) * span[i], -i)) if b - a > 1 else 0
                for a, b, lo, hi in segments]
        sizes = torch.tensor([prefix[b] - prefix[a] for a, b, _, _ in segments], device=frac.device)
        axis = torch.repeat_interleave(torch.tensor(axes, device=frac.device), sizes)
        seg = torch.repeat_interleave(torch.arange(len(segments), device=frac.device), sizes)
        vals = frac[order, axis]
        p = torch.argsort(vals, stable=True)
        p = p[torch.argsort(seg[p], stable=True)]
        order, vals = order[p], vals[p]
        cuts = [prefix[a + (b - a) // 2] for a, b, _, _ in segments if b - a > 1]
        cut_vals = iter(((vals[torch.tensor(cuts, device=frac.device) - 1]
                          + vals[torch.tensor(cuts, device=frac.device)]) / 2).tolist()) if cuts else iter(())
        nxt = []
        for (a, b, lo, hi), i in zip(segments, axes):
            if b - a == 1:
                nxt.append((a, b, lo, hi))
                continue
            m, v = a + (b - a) // 2, next(cut_vals)
            left_hi, right_lo = list(hi), list(lo)
            left_hi[i] = right_lo[i] = v
            nxt += [(a, m, lo, left_hi), (m, b, right_lo, hi)]
        segments = nxt
    return order


def partition(tile_shape, r, cell, owners_per_tile):
    """(order, counts): owners of tile t are ``torch.split(order, counts)[t]`` (``morton`` or ``rcb``)."""
    if tile_shape not in ('morton', 'rcb'):
        raise ValueError("partition() handles tile_shape='morton' or 'rcb'")
    if not len(r):
        raise ValueError('nonempty positions required')
    frac = wrapped_fractional(r, cell)
    face = heights(cell)
    counts = equal_counts(len(r), tile_count(len(r), owners_per_tile))
    if tile_shape == 'morton':
        return morton_order(frac, face), counts
    return rcb_order(frac, face, counts), counts


class ShapeStatistics:
    """Planner estimate of owners and halo nodes per tile for ``morton`` and ``rcb`` partitions.

    The partition is computed exactly. The halo is estimated on an occupancy grid of fractional bins (a sixth
    of the halo wide by default): a tile's nodes are the atoms in every bin whose nearest face lies within the halo
    distance (per axis, as the box expansion of the grid estimate) of a bin holding one of its owners.
    Windows wider than the cell count the wrapped bins again, as the periodic images of unrolled tiles.
    The estimate is conservative by at most one bin width per side."""

    def __init__(self, positions, cell, halo, device=None, bins_per_halo=6):
        dev = torch.device(device) if device is not None else torch.device('cpu')
        self.r = torch.as_tensor(positions, dtype=torch.float64, device=dev)
        self.cell = torch.as_tensor(cell, dtype=torch.float64, device=dev)
        self.frac = wrapped_fractional(self.r, self.cell)
        self.face = heights(self.cell)
        self.halo = float(halo)
        target = max(self.halo / bins_per_halo, 1e-6)
        nb = torch.clamp(torch.floor(self.face / target), min=1).to(torch.int64)
        while int(nb.prod()) > STATISTICS_MAX_BINS:
            nb = torch.clamp(nb * 4 // 5, min=1)
        self.nb = nb
        width = self.face / nb
        self.reach = (torch.floor(self.halo / width) + 1).to(torch.int64)   # nearest face within halo
        b = torch.minimum(torch.floor(self.frac * nb).to(torch.int64), nb - 1)
        self.bin = (b[:, 0] * nb[1] + b[:, 1]) * nb[2] + b[:, 2]
        self.bin_counts = torch.bincount(self.bin, minlength=int(nb.prod()))
        self._morton = None

    def order(self, tile_shape, counts):
        if tile_shape == 'morton':
            if self._morton is None:
                self._morton = morton_order(self.frac, self.face)
            return self._morton
        return rcb_order(self.frac, self.face, counts)

    def __call__(self, tile_shape, owners_per_tile):
        n = len(self.r)
        counts = equal_counts(n, tile_count(n, owners_per_tile))
        order = self.order(tile_shape, counts)
        T, dev, nb = len(counts), self.r.device, self.nb
        labels = torch.empty(n, dtype=torch.int64, device=dev)
        labels[order] = torch.repeat_interleave(torch.arange(T, device=dev), torch.tensor(counts, device=dev))
        NB = int(nb.prod())
        pairs = torch.unique(labels * NB + self.bin)
        tile, bins = pairs // NB, pairs % NB
        ijk = torch.stack([bins // (nb[1] * nb[2]), (bins // nb[2]) % nb[1], bins % nb[2]], 1)
        lo = torch.full((T, 3), 1 << 40, dtype=torch.int64, device=dev).scatter_reduce(
            0, tile[:, None].expand(-1, 3), ijk, 'amin')
        hi = torch.full((T, 3), -1, dtype=torch.int64, device=dev).scatter_reduce(
            0, tile[:, None].expand(-1, 3), ijk, 'amax')
        lo, hi = lo - self.reach, hi + self.reach
        size = hi - lo + 1
        nodes = torch.zeros(T, dtype=torch.int64, device=dev)
        volume = size.prod(1)
        by_volume = torch.argsort(volume).tolist()
        starts = torch.searchsorted(tile, torch.arange(T + 1, device=dev)).tolist()
        reach = self.reach.tolist()
        i = 0
        while i < T:
            S = size[by_volume[i]].clone()
            j = i + 1
            while j < T:
                S2 = torch.maximum(S, size[by_volume[j]])
                if int(S2.prod()) * (j - i + 1) > STATISTICS_BATCH_VOXELS:
                    break
                S, j = S2, j + 1
            batch = torch.tensor(by_volume[i:j], device=dev)
            sx, sy, sz = S.tolist()
            mask = torch.zeros((len(batch), sx, sy, sz), dtype=torch.float32, device=dev)
            sel = torch.cat([torch.arange(starts[t], starts[t + 1], device=dev) for t in by_volume[i:j]])
            local = torch.repeat_interleave(torch.arange(len(batch), device=dev),
                                            torch.tensor([starts[t + 1] - starts[t] for t in by_volume[i:j]], device=dev))
            c = ijk[sel] - lo[tile[sel]]
            mask[local, c[:, 0], c[:, 1], c[:, 2]] = 1.
            mask = mask[:, None]
            for axis, d in enumerate(reach):
                kernel = [1, 1, 1]; pad = [0, 0, 0]
                kernel[axis], pad[axis] = 2 * d + 1, d
                mask = torch.nn.functional.max_pool3d(mask, kernel, stride=1, padding=pad)
            mask = mask[:, 0] > 0
            axes = [(lo[batch, a][:, None] + torch.arange(S[a].item(), device=dev)[None]) % nb[a] for a in range(3)]
            index = ((axes[0][:, :, None, None] * nb[1] + axes[1][:, None, :, None]) * nb[2]
                     + axes[2][:, None, None, :])
            nodes[batch] = (self.bin_counts[index] * mask).sum((1, 2, 3))
            del mask, index
            i = j
        counts_t = torch.tensor(counts, device=dev)
        return counts, torch.maximum(nodes, counts_t).tolist()
