# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""CPU-only rank simulation of the production split solver and input geometry."""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
from threading import Barrier

import numpy as np
import pytest
import torch

from erstream.solvers.freespace.distributed import DistributedFreeSpaceFFT
from erstream.solvers.freespace.fft_solver import FreeSpaceFFT
from erstream.plan import isolated_memory


class SimOps:
    def __init__(self, rank, world, barrier, slots):
        self.rank, self.world, self.barrier, self.slots = rank, world, barrier, slots

    def collective(self, value, kind):
        self.slots[self.rank] = value
        self.barrier.wait(timeout=30)
        if kind == 'sum':
            result = torch.stack(self.slots).sum(0)
        elif kind == 'scatter':
            result = torch.stack(self.slots).sum(0).chunk(self.world, 0)[self.rank].clone()
        else:
            result = [self.slots[r][self.rank].clone() for r in range(self.world)]
        self.barrier.wait(timeout=30)
        return result

    def sum(self, value):
        return self.collective(value, 'sum')

    def scatter(self, value):
        return self.collective(value, 'scatter')

    def exchange(self, value):
        return self.collective(value, 'exchange')


@pytest.mark.parametrize('world', [1, 2, 3, 4, 8])
def test_distributed_split(world):
    gen = torch.Generator().manual_seed(16)
    r = torch.rand(9, 3, dtype=torch.float64, generator=gen) * 4
    q = torch.randn(9, dtype=torch.float64, generator=gen)
    kw = dict(near_backend='cpu', margin=2, spacing=1.3, chunk=4)
    ref = FreeSpaceFFT(**kw)
    want = ref.solve(r, q)
    barrier, slots = Barrier(world), [None] * world
    solvers = [DistributedFreeSpaceFFT(SimOps(rank, world, barrier, slots), **kw) for rank in range(world)]
    def check():
        with ThreadPoolExecutor(world) as pool:
            got = list(pool.map(lambda s: s.solve(r, q), solvers))
        for result in got:
            for a, b in zip(result, want):
                torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-12)
    check()
    # An evaporated atom exercises both directions of the exact far correction.
    r[-1] += 25
    want = ref.solve(r, q)
    check()


def test_builder_geometry():
    spec = importlib.util.spec_from_file_location('builder', Path(__file__).parents[1] / 'tools/build_droplet.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    a = mod.build_droplet(1000, density=1.0, seed=4)
    b = mod.build_droplet(1000, density=1.0, seed=4)
    np.testing.assert_array_equal(a['positions'], b['positions'])
    assert len(a['numbers']) == 1002
    p = a['positions'].reshape(-1, 3, 3)
    np.testing.assert_allclose(np.linalg.norm(p[:, 1:] - p[:, :1], axis=2), .9572, atol=1e-13)
    d = np.linalg.norm(a['positions'][:, None] - a['positions'][None], axis=2)
    intermolecular = np.arange(len(d))[:, None] // 3 != np.arange(len(d))[None] // 3
    assert d[intermolecular].min() > .8
    with pytest.raises(ValueError):
        mod.build_droplet(1000, density=1.0, radius=1)


def test_isolated_memory_matches_solver():
    r = torch.randn(80, 3, dtype=torch.float64) * 3
    for world in [1, 8]:
        opts = dict(method='split', spacing=1.2, margin=2)
        report = isolated_memory(r, gpus=world, solver_kwargs=opts)
        solver = FreeSpaceFFT(spacing=1.2, margin=2)
        solver.plan(r)
        assert report['padded'] == solver.box['padded']
        assert report['solver_bytes'] > 8 * np.prod(report['padded'])
    assert isolated_memory(r)['method'] == 'exact'
    with pytest.raises(MemoryError):
        isolated_memory(r, solver_kwargs=dict(method='split', max_grid_points=1))


def test_planner_reserves_isolated_grid():
    from erstream.plan import plan_tiles, FIXED_BYTES
    r = torch.rand(24, 3, dtype=torch.float64) * 8
    opts = dict(method='split', margin=2, spacing=1.2)
    mem = isolated_memory(r, gpus=2, solver_kwargs=opts)
    _, report = plan_tiles(r, None, rc=1, hops=1, skin=0, gpus=2, precision='mixed',
                           isolated_kwargs=opts, device='cpu', total_memory=20e9, candidates=(2,))
    assert report['isolated'] == mem
    with pytest.raises(RuntimeError, match='no tile count fits'):
        plan_tiles(r, None, rc=1, hops=1, skin=0, gpus=2, precision='mixed',
                   isolated_kwargs=opts, device='cpu', total_memory=FIXED_BYTES + mem['solver_bytes'], candidates=(2,))


def test_open_balanced_tiles_cover_atoms_once():
    from erstream.core.tiled import TiledIsolated
    from erstream.plan.resource import balance_tiles
    obj = object.__new__(TiledIsolated)
    obj.k, obj.W = (3, 3, 3), 4
    obj.hops, obj.rc, obj.skin = 2, 0.5, 0.1
    r = torch.randn(200, 3, dtype=torch.float64)
    obj.W = 1
    original = obj._tiles(r)
    expected = balance_tiles(original, r, None, obj.k, obj.hops * (obj.rc + obj.skin), 4)
    obj.W = 4
    tiles = obj._tiles(r)
    torch.testing.assert_close(torch.cat(tiles), torch.cat(expected))
    assert [len(t) for t in tiles] == [len(t) for t in expected]
    assert torch.equal(torch.cat(tiles).sort().values, torch.arange(len(r)))


def test_fast_split_projection_adjoint():
    from erstream.solvers.freespace.term import FFTIsolatedTerm, fast_long_range
    from mace_er.nvalchemi.driver import _long_range_global
    r = torch.randn(12, 3, dtype=torch.float64)
    q = torch.randn(12, dtype=torch.float64)
    term = FFTIsolatedTerm(.6, method='split', near_backend='cpu', margin=2)
    want = _long_range_global(r, torch.zeros(3, 3, dtype=r.dtype), q, r.device, r.dtype,
                              total_charge=1.5, term=term)
    got = fast_long_range(term, r, q, 1.5)
    for key in want:
        torch.testing.assert_close(got[key], want[key], atol=1e-12, rtol=1e-12)


def test_protocol_config():
    from erstream.cli import read_config
    cfg = read_config(Path(__file__).parents[1] / 'examples/droplet-10m.yaml')
    assert [s['steps'] for s in cfg['stages']] == [3000, 2000, 20000, 100000]
    assert cfg['run']['frame_every'] == 1000 and cfg['run']['checkpoint_every'] == 5000
