# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Linear-time owned/halo tiles for one-hop DPA4C.

The pinned ``deepmd_lr.nvalchemi.partition.partition_system`` is written for a
handful of ranks: for every partition it scans all ``27 N`` periodic images
(bounding-box test) and all ``N`` owners (``owner == p``), so building ``T``
partitions costs ``O(N T)``. With a fixed tile size ``T`` grows like ``N`` and
the rebuild is ``O(N^2)``; the sequential FP64 reference uses thousands of
tiles, where this dominated everything.

DPA4C is strictly one-hop: a tile needs its owned atoms plus every periodic
image within ``rcut + skin`` of one of them, nothing further. So the images
are never materialised. Folded atoms are binned once on a fractional grid whose
bin width is at least the halo reach; a tile's candidate ghosts are the atoms
of the bins adjacent to its owned atoms' bins, with the lattice image implied
by how far a virtual bin index wraps. Total work is ``O(N log N)`` for the
binning sort and ``O(sum of tile node counts)`` for the halos.

The result is the pinned partitioner's, element for element, for the same
grid: the same owner rule (equal-count cuts by fractional key, axis by axis),
the same exact closed-ball test (``cKDTree`` on the owned atoms, queried with
the same image coordinates), and the same ghost order (lattice-shift index of
``_image_shifts``, then atom). Only the candidate prefilter differs, and both
prefilters are supersets of the exact set. Tests compare the two directly.

The grid is chosen for the tile size rather than factorised from a count:
``decomposition_grid(ceil(N / tile_atoms))`` returns slabs whenever the count
is prime, and a slab's halo grows with the cross-section, i.e. with ``N``.
"""
import math
from itertools import product

import numpy as np
from scipy.spatial import cKDTree



def _pinned():
    """The pinned partition module, imported on use (planning imports stay plugin-free)."""
    from deepmd_lr.nvalchemi import partition
    return partition

# Relative margin on the bin width: a bin is at least the halo reach times
# (1 + _MARGIN), so the round-off of fractional coordinates (~1e-15) can never
# move an in-range image past the adjacent bin.
_MARGIN = 1e-6


def _fold(coord, cell, pbc):
    """Pinned folding and fractional keys (see ``partition_system``)."""
    inverse = np.linalg.inv(cell)
    image = np.where(pbc, np.floor(coord @ inverse), 0.0).astype(np.int64)
    folded = coord - image @ cell
    frac = folded @ inverse
    keys = np.empty_like(frac)
    for axis in range(3):
        key = frac[:, axis]
        if pbc[axis]:
            key = key - np.floor(key)
        else:
            lo, hi = key.min(), key.max()
            key = (key - lo) / (hi - lo + 1e-12)
        keys[:, axis] = key
    return image, folded, frac, keys


def _grid_cell(cell, frac, pbc):
    """Cell edges as the grid sees them: an open axis counts its atom extent."""
    grid_cell = np.array(cell, dtype=np.float64)
    for axis in range(3):
        if not pbc[axis]:
            extent = frac[:, axis].max() - frac[:, axis].min()
            grid_cell[axis] *= max(extent, 1e-6)
    return grid_cell


def _validate(coord, cell, pbc):
    coord = np.asarray(coord, dtype=np.float64)
    cell = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    pbc = tuple(bool(p) for p in np.broadcast_to(np.asarray(pbc, dtype=bool), (3,)))
    if coord.ndim != 2 or coord.shape[1] != 3 or not len(coord):
        raise ValueError('coord must be a nonempty N x 3 array')
    return coord, cell, pbc


def pinned_grid(coord, cell, rcut, n_partitions, pbc=(True, True, True)):
    """The grid the pinned ``partition_system`` would use for ``n_partitions``."""
    coord, cell, pbc = _validate(coord, cell, pbc)
    _, _, frac, _ = _fold(coord, cell, pbc)
    return _pinned().decomposition_grid(_grid_cell(cell, frac, pbc), n_partitions, rcut)


def tile_grid(coord, cell, rcut, skin, tile_atoms, pbc=(True, True, True)):
    """The tile grid for at most about ``tile_atoms`` owned atoms per tile.

    Minimises the total node count ``prod_a (l_a + 2 h n_a)`` (``h`` the halo
    width, ``l_a`` the grid edge) over grids of ``ceil(N / tile_atoms) <=
    n0 n1 n2 <= N`` tiles; a grid with more tiles than the minimum is chosen
    only when it carries less halo in total. Ties go to fewer tiles, then to the
    grid that cuts the lowest axis first.
    """
    coord, cell, pbc = _validate(coord, cell, pbc)
    if type(tile_atoms) is not int or tile_atoms < 1:
        raise ValueError('tile_atoms must be a positive integer')
    n = len(coord)
    need = max(1, math.ceil(n / tile_atoms))
    _, _, frac, _ = _fold(coord, cell, pbc)
    l0, l1, l2 = (float(x) for x in np.linalg.norm(_grid_cell(cell, frac, pbc), axis=1))
    halo2 = 2.0 * (float(rcut) + float(skin))
    best = None
    for n0 in range(1, need + 1):
        for n1 in range(1, -(-need // n0) + 1):
            n2 = -(-need // (n0 * n1))
            grid = (n0, n1, n2)
            count = n0 * n1 * n2
            if count > n:
                continue
            cost = (l0 + halo2 * n0) * (l1 + halo2 * n1) * (l2 + halo2 * n2)
            key = (round(cost, 6), count, -n0, -n1)
            if best is None or key < best[0]:
                best = (key, grid)
    if best is None:
        raise ValueError(f'no tile grid of at least {need} tiles fits {n} atoms')
    return best[1]


def partition_grid(coord, cell, rcut, grid, pbc=(True, True, True), skin=0.0):
    """Owned/halo partitions on an explicit ``(n0, n1, n2)`` grid, in O(N log N).

    Element-for-element the pinned ``partition_system`` for the same grid; see
    the module docstring. Returns ``Partition`` objects in grid order.
    """
    coord, cell, pbc = _validate(coord, cell, pbc)
    grid = tuple(int(g) for g in grid)
    n_atoms = len(coord)
    if len(grid) != 3 or min(grid) < 1:
        raise ValueError(f'grid must be three positive integers, got {grid}')
    if math.prod(grid) > n_atoms:
        raise ValueError(f'{math.prod(grid)} partitions requested for only {n_atoms} atoms')
    pinned = _pinned()
    image, folded, frac, keys = _fold(coord, cell, pbc)

    # Owners: the pinned equal-count cuts, one axis at a time.
    groups = [np.arange(n_atoms)]
    for axis in range(3):
        if grid[axis] == 1:
            continue
        groups = [piece for group in groups
                  for piece in np.array_split(group[np.argsort(keys[group, axis], kind='stable')], grid[axis])]
    owner = np.empty(n_atoms, dtype=np.int64)
    for p, members in enumerate(groups):
        owner[members] = p

    halo = float(rcut) + float(skin)
    shifts = pinned._image_shifts(cell, pbc, halo)
    reach_n = -shifts.min(axis=0)  # the pinned image range per axis
    offsets = shifts @ cell
    reach = halo / pinned._perpendicular_widths(cell)
    bound = np.nextafter(halo, np.inf)

    # Fractional bins of width >= reach (with margin) per axis. A periodic axis
    # spans [0, 1) and wraps; an open axis spans the atoms' extent and does not.
    origin = np.where(pbc, 0.0, frac.min(axis=0))
    span = np.where(pbc, 1.0, np.maximum(frac.max(axis=0) - frac.min(axis=0), 1e-12))
    want = reach * (1.0 + _MARGIN) + 1e-12
    nbin = np.maximum(1, np.floor(span / want)).astype(np.int64)
    width = span / nbin
    dilate = np.ceil(want / width).astype(np.int64)
    abin = np.clip(np.floor((frac - origin) / width).astype(np.int64), 0, nbin - 1)
    linear = (abin[:, 0] * nbin[1] + abin[:, 1]) * nbin[2] + abin[:, 2]
    by_bin = np.argsort(linear, kind='stable')
    start = np.zeros(int(np.prod(nbin)) + 1, dtype=np.int64)
    np.cumsum(np.bincount(linear, minlength=int(np.prod(nbin))), out=start[1:])
    stencil = np.array(list(product(*(range(-d, d + 1) for d in dilate))), dtype=np.int64)
    width_shift = 2 * reach_n + 1

    partitions = []
    for p, members in enumerate(groups):
        owned = np.sort(members)
        # Virtual bins around the owned atoms' bins; the integer quotient of a
        # virtual bin by the bin count is the lattice image it stands for.
        virtual = np.unique((np.unique(abin[owned], axis=0)[:, None, :] + stencil[None]).reshape(-1, 3), axis=0)
        inside = np.all(pbc | ((virtual >= 0) & (virtual < nbin)), axis=1)
        virtual = virtual[inside]
        base = np.mod(virtual, nbin)
        lattice = np.floor_divide(virtual, nbin)
        cell_id = (base[:, 0] * nbin[1] + base[:, 1]) * nbin[2] + base[:, 2]
        counts = start[cell_id + 1] - start[cell_id]
        total = int(counts.sum())
        first = np.repeat(start[cell_id] - np.cumsum(counts) + counts, counts)
        atoms = by_bin[first + np.arange(total)]
        lattice = np.repeat(lattice, counts, axis=0)
        # Drop the owned atoms' own unshifted copies, as the pinned rule does.
        keep = ~((owner[atoms] == p) & np.all(lattice == 0, axis=1))
        atoms, lattice = atoms[keep], lattice[keep]
        # The pinned rule considers only the images of ``_image_shifts``. A
        # candidate beyond it (possible only when one bin spans the whole axis)
        # lies farther than the halo from every owned atom, so dropping it
        # changes nothing but keeps the candidates within the pinned table.
        near = np.all(np.abs(lattice) <= reach_n, axis=1)
        atoms, lattice = atoms[near], lattice[near]
        shift_index = ((lattice[:, 0] + reach_n[0]) * width_shift[1]
                       + (lattice[:, 1] + reach_n[1])) * width_shift[2] + (lattice[:, 2] + reach_n[2])
        if len(atoms):
            points = folded[atoms] + offsets[shift_index]
            nearest, _ = cKDTree(folded[owned]).query(points, k=1, distance_upper_bound=bound, workers=-1)
            hit = np.isfinite(nearest)
            atoms, shift_index = atoms[hit], shift_index[hit]
        order = np.argsort(shift_index * n_atoms + atoms, kind='stable')
        atoms, shift_index = atoms[order], shift_index[order]
        ghost_image = shifts[shift_index] - image[atoms]
        owned_image = -image[owned]
        partitions.append(pinned.Partition(owned=owned, ghost=atoms, ghost_shift=ghost_image @ cell,
                                           owned_shift=owned_image @ cell, ghost_image=ghost_image,
                                           owned_image=owned_image))
    return partitions
