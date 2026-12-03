# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Linear-time DPA4C halo tiles: identical to the pinned partitioner, linear work.

Host-only (numpy/scipy). The pinned ``partition_system`` is the oracle: for the
same grid every partition must carry the same owned atoms, ghosts, ghost order
and lattice images. The scaling guards count work deterministically (query
sizes and scanned candidates), never wall time.
"""
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('deepmd', reason='the pinned partitioner imports the DPA runtime')


@pytest.fixture(autouse=True)
def _pinned_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / 'plugins/deepmd-lr'))


def _water(nmol, cell, seed):
    rng = np.random.default_rng(seed)
    oxygen = rng.uniform(0, 1, (nmol, 3)) @ cell
    shape = np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    return (oxygen[:, None] + shape[None]).reshape(-1, 3)


CASES = {
    'cubic': (np.diag([14., 14., 14.]), (True, True, True), 0.0),
    'triclinic': (np.array([[13., 0, 0], [3.1, 12., 0], [-2.2, 1.7, 11.]]), (True, True, True), 0.0),
    'thin': (np.diag([18., 16., 4.1]), (True, True, True), 0.0),  # several images on z
    'slab': (np.diag([14., 13., 30.]), (True, True, False), 0.0),
    'unwrapped': (np.diag([14., 14., 14.]), (True, True, True), 23.0),
}


def _assert_same(ours, pinned):
    assert len(ours) == len(pinned)
    for a, b in zip(ours, pinned):
        np.testing.assert_array_equal(a.owned, b.owned)
        np.testing.assert_array_equal(a.ghost, b.ghost)
        np.testing.assert_array_equal(a.ghost_image, b.ghost_image)
        np.testing.assert_array_equal(a.owned_image, b.owned_image)
        np.testing.assert_array_equal(a.ghost_shift, b.ghost_shift)
        np.testing.assert_array_equal(a.owned_shift, b.owned_shift)


@pytest.mark.parametrize('case', sorted(CASES))
@pytest.mark.parametrize('count', [1, 2, 5, 8, 12])
def test_partition_grid_equals_pinned_partitioner(case, count):
    from deepmd_lr.nvalchemi.partition import partition_system
    from erstream.backends.dpa4c.halo_tiles import partition_grid, pinned_grid
    cell, pbc, spread = CASES[case]
    coord = _water(60, cell, seed=sorted(CASES).index(case))
    if not pbc[2]:
        coord[:, 2] = 8. + (coord[:, 2] % 12.)  # an open slab with vacuum
    if spread:
        coord += np.random.default_rng(5).integers(-2, 3, (len(coord), 3)) * np.diag(cell) * pbc
        coord[::7] += spread
    for rcut, skin in ((3.0, 0.4), (4.5, 1.0)):
        grid = pinned_grid(coord, cell, rcut, count, pbc)
        ours = partition_grid(coord, cell, rcut, grid, pbc, skin=skin)
        _assert_same(ours, partition_system(coord, cell, rcut, count, pbc=pbc, skin=skin))


def test_tile_grid_avoids_slabs_and_respects_tile_size():
    from deepmd_lr.nvalchemi.partition import decomposition_grid
    from erstream.backends.dpa4c.halo_tiles import tile_grid
    cell = np.diag([40., 40., 40.])
    coord = _water(2000, cell, seed=3)  # 6000 atoms
    # 6000 / 1201 -> 5 tiles: a prime count, which the pinned grid cuts into slabs.
    assert decomposition_grid(cell, 5, 3.0) == (5, 1, 1)
    grid = tile_grid(coord, cell, 3.0, 0.4, 1201)
    assert np.prod(grid) >= 5 and max(grid) < 5  # not slabs: (3, 2, 1) carries less halo than (5, 1, 1)
    assert tile_grid(coord, cell, 3.0, 0.4, 6000) == (1, 1, 1)
    assert np.prod(tile_grid(coord[:12], cell, 3.0, 0.4, 1)) == 12  # never more tiles than atoms
    with pytest.raises(ValueError, match='tile_atoms'):
        tile_grid(coord, cell, 3.0, 0.4, 0)


def _work(monkeypatch, nmol, tile_atoms):
    """Per-tile candidate and node counts from one tiled build."""
    from erstream.backends.dpa4c import halo_tiles
    queried = []
    real = halo_tiles.cKDTree

    class Counting(real):
        def query(self, points, *args, **kwargs):
            queried.append(len(points))
            return super().query(points, *args, **kwargs)

    monkeypatch.setattr(halo_tiles, 'cKDTree', Counting)
    length = (nmol * 3 / 0.1) ** (1 / 3)  # water-like density, 0.1 atoms/A^3
    cell = np.diag([length] * 3)
    coord = _water(nmol, cell, seed=11)
    grid = halo_tiles.tile_grid(coord, cell, 3.0, 0.4, tile_atoms)
    parts = halo_tiles.partition_grid(coord, cell, 3.0, grid, skin=0.4)
    return np.array(queried), np.array([p.n_node for p in parts]), len(coord)


def test_tile_work_is_independent_of_system_size(monkeypatch):
    # Fixed tile size, 8x the atoms: the candidates scanned per tile must not
    # grow with N (the pinned partitioner scans all 27 N images per partition).
    small_q, small_nodes, small_n = _work(monkeypatch, 1000, 375)
    large_q, large_nodes, large_n = _work(monkeypatch, 8000, 375)
    assert large_n == 8 * small_n and len(large_q) == len(large_nodes) == 8 * len(small_q)
    # The pinned rule would scan 8x the images per tile here; bin alignment
    # alone moves these by tens of percent.
    assert large_q.mean() <= 1.25 * small_q.mean() and large_q.max() <= 1.5 * small_q.max()
    assert large_nodes.mean() <= 1.1 * small_nodes.mean()
    # Candidates are a bounded multiple of the halo they produce.
    assert (large_q <= 3 * large_nodes).all()
