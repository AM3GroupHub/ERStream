# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Sequential-tile FP64 reference reproduces the whole-system reference.

CPU, real DPA4C model, dense CPU neighbor-list fixture (the same fixture as the
spatial-rank tests). Tiles change only the summation order across tiles.
"""
import numpy as np
import pytest
import torch

from erstream.backends.dpa4c.tiled_reference import TiledReference
from .test_multigpu import model_fixture, runtime, water

OUTPUTS = ('charge', 'dE_dq', 'born_charge', 'virial', 'atom_energy')


def config(atype, tile_atoms):
    return dict(devices=['cpu'], atype=atype, charge_spin=(1., 2.), eps_inf=4., skin=0.4,
                settings={'compress': False}, tile_atoms=tile_atoms)


@pytest.mark.parametrize('tile_atoms', [12, 6, 3, 1])
def test_tiles_match_whole_system_reference(monkeypatch, tile_atoms):
    driver = runtime(monkeypatch)
    coord, atype, cell = water()
    model = model_fixture()
    cfg = config(atype, tile_atoms)
    ev = TiledReference(model, atype, cell, cfg)
    try:
        ev.compute_born = True
        ev.set_compute_virial(True)
        for step in range(3):
            moved = coord.copy()
            moved[1] += 0.01 if step == 1 else 0.7 if step == 2 else 0.
            if step == 2:
                moved[::3] += cell[0]  # image-invariant rebuilding
            ref = driver.evaluate_partitioned(model, moved, atype, cell, devices=['cpu'], compute_born=True,
                compute_virial=True, charge_spin=cfg['charge_spin'], eps_inf=cfg['eps_inf'],
                long_range_energy=ev.term)
            energy, force = ev(moved)
            assert ev.tiles == int(np.prod(ev.grid)) >= max(1, -(-len(coord) // tile_atoms))
            assert energy == pytest.approx(float(ref['energy']), abs=2e-12, rel=2e-12)
            torch.testing.assert_close(force, ref['force'], atol=2e-12, rtol=2e-12)
            for key in OUTPUTS:
                torch.testing.assert_close(ev.results[key], ref[key], atol=2e-12, rtol=2e-12)
            assert ev.results['born_charge'].shape == (len(coord), 3, 3)
            assert all(value.dtype == torch.float64 for value in ev.results.values())
        assert ev.last['tiles'] == ev.tiles and ev.last['passes'] == 2
    finally:
        ev.close()


def test_outputs_optional_and_options_refused(monkeypatch):
    runtime(monkeypatch)
    coord, atype, cell = water()
    model = model_fixture()
    ev = TiledReference(model, atype, cell, config(atype, 4))
    try:
        ev(coord)
        assert 'born_charge' not in ev.results and 'virial' not in ev.results
        assert np.isfinite(ev.results['force'].numpy()).all()
    finally:
        ev.close()
    with pytest.raises(ValueError, match='tile_atoms'):
        TiledReference(model, atype, cell, config(atype, 0))
    with pytest.raises(ValueError, match='compress=false'):
        TiledReference(model, atype, cell, dict(config(atype, 4), settings={'compress': 0.01}))


@pytest.mark.parametrize('settings, message', [
    (dict(execution='reference', compress=False, reference_tile_atoms=0), 'positive integer'),
    (dict(execution='reference', compress=False, reference_tile_atoms=True), 'positive integer'),
    (dict(execution='reference', reference_tile_atoms=4096), 'compress=false'),
    (dict(execution='optimized', native_artifact='unused', hardware_profile='rtx5090', reference_tile_atoms=4096),
     'execution=reference'),
])
def test_public_tile_option_validation(settings, message):
    from erstream.backends.dpa4c import backend
    with pytest.raises(ValueError, match=message):
        backend.validate_options(dict(precision='fp64', dpa4c=settings) if 'optimized' not in str(settings)
                                 else dict(dpa4c=settings))
    backend.validate_options(dict(precision='fp64', dpa4c=dict(execution='reference', compress=False,
                                                               reference_tile_atoms=4096)))
    with pytest.raises(ValueError, match='one explicit GPU'):
        backend.validate_options(dict(devices='all', precision='fp64', dpa4c=dict(
            execution='reference', compress=False, reference_tile_atoms=4096)))
    with pytest.raises(ValueError, match='one explicit GPU'):
        backend.validate_options(dict(devices=2, precision='fp64', dpa4c=dict(
            execution='reference', compress=False, reference_tile_atoms=4096)))


def test_runtime_total_charge_reaches_tile_forwards(monkeypatch):
    runtime(monkeypatch)
    from types import SimpleNamespace
    from erstream.backends.dpa4c import backend
    coord, atype, cell = water()
    cls = next(c for c in vars(backend).values() if isinstance(c, type) and 'set_total_charge' in vars(c))
    ev = TiledReference(model_fixture(), atype, cell, config(atype, 4))
    fresh = TiledReference(model_fixture(), atype, cell, dict(config(atype, 4), charge_spin=(0., 2.)))
    try:
        owner = SimpleNamespace(_closed=False, charge_spin=(1., 2.), execution='reference', settings={},
                                evaluator=ev, plan={'execution_receipt': {}})
        cls.set_total_charge(owner, 0.0)
        assert ev.charge_spin == ev.local.charge_spin == (0., 2.)
        for item in (ev, fresh):
            item.compute_born = True
            item.set_compute_virial(True)
        energy, force = ev(coord)
        reference, reference_force = fresh(coord)
        assert energy == pytest.approx(reference, abs=1e-12)
        torch.testing.assert_close(force, reference_force, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(ev.results['born_charge'], fresh.results['born_charge'], atol=1e-12, rtol=1e-12)
    finally:
        ev.close()
        fresh.close()


class _SystemSizedAllocations:
    """Count fresh tensors with a dimension equal to the atom count.

    A TorchDispatchMode sees every operator; an output whose storage is not one
    of the inputs' storages is a new allocation (views and in-place updates of
    the global outputs are not). Deterministic: no timing.
    """
    def __init__(self, n):
        from torch.utils._python_dispatch import TorchDispatchMode
        from torch.utils._pytree import tree_leaves
        counter = self

        class Mode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                out = func(*args, **(kwargs or {}))
                inputs = {t.untyped_storage().data_ptr() for t in tree_leaves((args, kwargs))
                          if isinstance(t, torch.Tensor)}
                for t in tree_leaves(out):
                    if (isinstance(t, torch.Tensor) and n in t.shape
                            and t.untyped_storage().data_ptr() not in inputs):
                        counter.count += 1
                return out

        self.count, self.mode = 0, Mode()


def _water_box(nmol, seed=0):
    rng = np.random.default_rng(seed)
    length = (nmol * 3 / 0.1) ** (1 / 3)
    oxygen = rng.uniform(0, length, (nmol, 3))
    coord = (oxygen[:, None] + np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])[None]).reshape(-1, 3)
    return coord, np.tile([0, 1, 1], nmol), np.diag([length] * 3)


def test_tile_passes_allocate_nothing_system_sized(monkeypatch):
    # O(N) evaluation: the number of N-sized allocations is a constant of the
    # evaluation (global outputs, PME), not of the tile count. A per-tile
    # N-sized buffer (zeroed force/BEC scratch, full-system masks) makes it
    # grow with the tiles and the whole evaluation O(N x tiles).
    driver = runtime(monkeypatch)
    coord, atype, cell = _water_box(256)
    n = len(coord)
    model = model_fixture()
    counts, results = {}, {}
    for tile_atoms in (100, 30):
        ev = TiledReference(model, atype, cell, config(atype, tile_atoms))
        try:
            ev.compute_born = True
            ev.set_compute_virial(True)
            ev._topology(coord)
            assert max(p.n_node for p in ev._parts) < n  # a tile is smaller than the system
            alloc = _SystemSizedAllocations(n)
            with alloc.mode:
                ev(coord)
            counts[ev.tiles] = alloc.count
            results[ev.tiles] = dict(ev.results)
        finally:
            ev.close()
    (few, many) = sorted(counts)
    assert many >= 3 * few
    assert counts[few] == counts[many]
    for key in OUTPUTS + ('force',):
        torch.testing.assert_close(results[few][key], results[many][key], atol=2e-12, rtol=2e-12)
    ref = driver.evaluate_partitioned(model, coord, atype, cell, devices=['cpu'], compute_born=True,
        compute_virial=True, charge_spin=(1., 2.), eps_inf=4., long_range_energy=ev.term)
    for key in OUTPUTS + ('force',):
        torch.testing.assert_close(results[many][key], ref[key], atol=2e-12, rtol=2e-12)
