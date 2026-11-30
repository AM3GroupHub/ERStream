# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Tile shapes change only which owners are evaluated together: grid, morton and rcb give the same outputs."""
import numpy as np
import pytest
import torch

from erstream import build_evaluator
from erstream.core import tile_shapes
from test_model_pipeline import small_model
from test_pair_first_order_default import water_box


@pytest.fixture(scope='module')
def paths(tmp_path_factory):
    root = tmp_path_factory.mktemp('tile-shapes')
    out = {}
    for name, layers in (('t1', 1), ('t2', 2)):
        out[name] = root / f'{name}.model'
        torch.save(small_model(num_interactions=layers), out[name])
    return out


def evaluate(path, atoms, *, topology='stored', **layout):
    ev = build_evaluator(path, atoms, devices=['cpu'], cueq=False, precision='fp64', compute_born=True,
                         compute_virial=True, response='recompute', mesh_spacing=1.5, spline_order=4,
                         warmup=False, topology=topology, **layout)
    try:
        r = torch.tensor(atoms.positions)
        out = []
        for offset in (0., 1e-3):          # first call builds; the second reuses the topology (skin)
            energy, force = ev(r + offset)
            out.append(dict(energy=torch.tensor(energy), forces=force.clone(),
                            charges=torch.as_tensor(np.asarray(ev.ev.results['charge'])).clone(),
                            pair=torch.as_tensor(np.asarray(ev.ev.results['born'])).clone(),
                            stress=torch.tensor(ev.stress)))
        ts = ev.ev.tileset()
        metrics = dict(plan=dict(ev.plan), tiles=ts.stats['tiles'], owners=ts.stats['owners'],
                       nodes=[m['nodes'] for m in ts.metrics.values()])
    finally:
        ev.close()
    return out, metrics


def assert_same(actual, reference, tol=1e-11):
    for a_step, b_step in zip(actual, reference):
        for key, b in b_step.items():
            a = a_step[key]
            err = float((a - b).abs().max())
            assert err <= tol * max(1.0, float(b.abs().max())), (key, err)


@pytest.mark.parametrize('model', ['t1', 't2'])
@pytest.mark.parametrize('topology', ['stored', 'stream'])
def test_shapes_identical_outputs(paths, model, topology):
    atoms = water_box(n_molecules=18, displaced=True)        # owners shifted by whole lattice vectors
    reference, ref_metrics = evaluate(paths[model], atoms, topology=topology, tiles=2)
    assert ref_metrics['plan']['tile_shape'] == 'grid'
    for shape in ('morton', 'rcb'):
        out, metrics = evaluate(paths[model], atoms, topology=topology, tile_shape=shape, owners_per_tile=11)
        assert_same(out, reference)
        assert metrics['tiles'] == 5 and metrics['owners'] == len(atoms)
        choice = metrics['plan']['choice']
        assert (choice['tile_shape'], choice['owners_per_tile'], choice['tiles'], choice['grid']) == (shape, 11, 5, None)
        assert metrics['plan']['zstar_method'] == ref_metrics['plan']['zstar_method']
    assert ref_metrics['plan']['zstar_method'] == ('one_hop' if model == 't1' else 'multi_hop')


def test_single_tile_and_one_owner_tiles(paths):
    atoms = water_box(n_molecules=6, displaced=True)
    reference, _ = evaluate(paths['t2'], atoms, tiles=1)
    for shape in ('morton', 'rcb'):
        for owners in (len(atoms), 1):
            out, metrics = evaluate(paths['t2'], atoms, tile_shape=shape, owners_per_tile=owners)
            assert metrics['tiles'] == (1 if owners == len(atoms) else len(atoms))
            assert_same(out, reference)


@pytest.mark.parametrize('shape', ['morton', 'rcb'])
def test_partition_is_equal_count_permutation(shape):
    gen = torch.Generator().manual_seed(4)
    cell = torch.tensor([[30., 0, 0], [2, 40, 0], [1, 1, 50]], dtype=torch.float64)
    frac = torch.rand(5000, 3, generator=gen, dtype=torch.float64)
    shifts = torch.randint(-2, 3, (5000, 3), generator=gen).double()
    r = frac @ cell
    order, counts = tile_shapes.partition(shape, r, cell, 333)
    assert len(counts) == 16 and max(counts) - min(counts) <= 1 and max(counts) <= 333
    assert torch.equal(order.sort().values, torch.arange(5000))
    # Lattice translations of owners leave the partition unchanged.
    moved, _ = tile_shapes.partition(shape, r + shifts @ cell, cell, 333)
    assert torch.equal(moved, order)
    if shape == 'rcb':
        boxes = [(frac[t].min(0).values, frac[t].max(0).values) for t in torch.split(order, counts)]
        for i, (lo_i, hi_i) in enumerate(boxes):
            for lo_j, hi_j in boxes[i + 1:]:
                assert bool(((hi_i <= lo_j) | (hi_j <= lo_i)).any()), 'rcb tiles must be disjoint boxes'


def test_validation(paths):
    with pytest.raises(ValueError, match='tile_shape must be one of'):
        tile_shapes.validate('hilbert')
    with pytest.raises(ValueError, match='not tiles'):
        tile_shapes.validate('morton', 10, 2)
    with pytest.raises(ValueError, match='takes tiles'):
        tile_shapes.validate('grid', 10)
    with pytest.raises(ValueError, match='positive integer'):
        tile_shapes.validate('rcb', 0)
    atoms = water_box(n_molecules=4)
    with pytest.raises(TypeError, match='unknown_option'):
        build_evaluator(paths['t2'], atoms, devices=['cpu'], unknown_option=1)
    open_atoms = water_box(n_molecules=4, pbc=False)
    with pytest.raises(ValueError, match='fully periodic'):
        build_evaluator(paths['t2'], open_atoms, devices=['cpu'], cueq=False, tile_shape='rcb', owners_per_tile=4,
                        warmup=False)


def test_cli_tile_shape_options(tmp_path):
    from erstream.cli import read_config
    p = tmp_path / 'run.yaml'
    p.write_text('model: m\ninput: a\nevaluator:\n  unknown_option: 1\n')
    with pytest.raises(ValueError, match='unknown_option'):
        read_config(p)
    p.write_text('model: m\ninput: a\nevaluator:\n  tile_shape: rcb\n  owners_per_tile: 4096\n')
    assert read_config(p)['evaluator']['tile_shape'] == 'rcb'


@pytest.mark.parametrize('shape', ['morton', 'rcb'])
def test_planner_halo_estimate_is_conservative(paths, shape):
    """The planner's node estimate bounds the built tiles (including periodic images) from above."""
    atoms = water_box(n_molecules=40, box=12.0, displaced=True)
    _, metrics = evaluate(paths['t2'], atoms, tile_shape=shape, owners_per_tile=20)
    model = torch.load(paths['t2'], weights_only=False)
    halo = 2 * (float(model.r_max) + 2.0)                    # hops * (rc + default skin)
    stats = tile_shapes.ShapeStatistics(atoms.positions, atoms.cell.array, halo)
    owners, nodes = stats(shape, 20)
    assert owners == [20] * 6
    assert all(e >= b for e, b in zip(nodes, metrics['nodes'])), (nodes, metrics['nodes'])


def test_planner_candidates_for_shapes():
    from erstream.plan.resource import generate_candidates
    atoms = water_box(n_molecules=400, box=24.0, displaced=False)
    kw = dict(available=1, total_memory=32e9, gpu_name='cpu', rc=4., hops=2, born=True,
              response_per_atom_bytes=4000., device='cpu')
    for shape in ('morton', 'rcb'):
        report = generate_candidates(atoms.positions, atoms.cell.array, tile_shape=shape, **kw)
        ladder = [c['owners_per_tile'] for c in report['candidates'] if c['response'] == 'recompute']
        assert ladder == sorted(set(ladder), reverse=True) and ladder[0] == len(atoms)
        for c in report['candidates']:
            assert c['grid'] is None and c['tile_shape'] == shape
            assert c['tiles'] == len(c['owners']) == -(-len(atoms) // c['owners_per_tile'])
        fixed = generate_candidates(atoms.positions, atoms.cell.array, tile_shape=shape, owner_counts=[300], **kw)
        assert {c['owners_per_tile'] for c in fixed['candidates']} == {300}
    with pytest.raises(ValueError, match='owners per tile'):
        generate_candidates(atoms.positions, atoms.cell.array, tile_shape='rcb', grids=[(2, 2, 2)], **kw)


def test_multi_device_order_and_assignment(paths):
    """Equal-count tiles are dealt tiles[d::W] without grid balancing; tile metrics are keyed by ordinal."""
    from erstream.plan.resource import generate_candidates
    atoms = water_box(n_molecules=18, displaced=True)
    ev = build_evaluator(paths['t2'], atoms, devices=['cpu'], cueq=False, precision='fp64', tile_shape='rcb',
                         owners_per_tile=11, mesh_spacing=1.5, spline_order=4, warmup=False)
    try:
        backend = ev.ev
        assert backend.tile_key_grid() is None and backend.tileset().grid is None
        r = torch.tensor(atoms.positions)
        cell = torch.tensor(atoms.cell.array)
        single = backend._tile_order(r, cell)
        backend.W = 2
        order, counts = backend._tile_order(r, cell)
        assert torch.equal(order, single[0]) and counts == single[1] == [11, 11, 11, 11, 10]
    finally:
        ev.close()
    report = generate_candidates(atoms.positions, atoms.cell.array, available=2, force_devices=True,
                                 total_memory=32e9, gpu_name='cpu', rc=4., hops=2, born=True,
                                 response_per_atom_bytes=4000., device='cpu', tile_shape='morton', owner_counts=[11])
    for c in report['candidates']:
        assert c['devices'] == 2 and c['assignment'] == [[0, 2, 4], [1, 3]]
