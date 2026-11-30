# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""The Z*(pair) method follows the architecture: one_hop for one-hop MACE models, multi_hop otherwise.

Exactness of one_hop vs multi_hop in every execution mode, including streamed topology."""
import numpy as np
import pytest
import torch
from ase import Atoms

from erstream import build_evaluator
from erstream.core.pair.method import architecture, resolve
from test_model_pipeline import small_model


def water_box(n_molecules=16, box=9.0, seed=5, displaced=True, pbc=True):
    """Small water-like box; with ``displaced`` some atoms leave the cell by whole lattice vectors (MD-like)."""
    rng = np.random.RandomState(seed)
    centres = rng.uniform(0, box, size=(n_molecules, 3))
    positions, symbols = [], []
    for c in centres:
        positions += [c, c + [0.96, 0, 0], c + [-0.24, 0.93, 0]]
        symbols += ['O', 'H', 'H']
    positions = np.array(positions) + rng.normal(scale=0.05, size=(3 * n_molecules, 3))
    cell = np.array([[box, 0, 0], [0.3, box, 0], [0.2, -0.4, box]])
    if displaced:
        shifts = rng.randint(-2, 3, size=(len(positions), 3))
        shifts[rng.rand(len(positions)) < 0.5] = 0
        positions = positions + shifts @ cell
    atoms = Atoms(''.join(symbols), positions=positions, cell=cell, pbc=pbc)
    atoms.info['total_charge'] = 0.0
    return atoms


def run(path, atoms, schedule, *, precision='fp64', tiles=2, steps=2, **options):
    ev = build_evaluator(path, atoms, devices=['cpu'], cueq=False, precision=precision, tiles=tiles,
                         compute_born=True, pair_schedule=schedule, response=options.pop('response', 'recompute'),
                         mesh_spacing=1.5, spline_order=4, warmup=False,
                         solver_kwargs=options.pop('solver_kwargs', None if any(atoms.pbc) else {'near_backend': 'cpu'}),
                         **options)
    try:
        plan = dict(ev.plan)
        for _ in range(steps):
            energy, force = ev(torch.tensor(atoms.positions))
        out = dict(energy=torch.tensor(energy), forces=force.clone(),
                   charges=torch.as_tensor(np.asarray(ev.ev.results['charge'])).clone(),
                   pair=torch.as_tensor(np.asarray(ev.ev.results['born'])).clone())
        if options.get('compute_virial'):
            out['virial'] = torch.tensor(ev.virial)
    finally:
        ev.close()
    return plan, out


def assert_exact(actual, reference, tol=1e-10, label=''):
    for name, ref in reference.items():
        a, b = actual[name].double(), ref.double()
        err = (a - b).abs().max().item()
        scale = max(b.abs().max().item(), 1.0)
        print(f'{label}{name}: max_abs={err:.3e}')
        assert err <= tol * scale, (name, err)
    for i in range(3):
        for j in range(3):
            err = (actual['pair'][:, i, j] - reference['pair'][:, i, j]).abs().max().item()
            assert err <= tol, (i, j, err)


@pytest.fixture
def t1_path(tmp_path):
    path = tmp_path / 't1.model'
    torch.save(small_model(num_interactions=1), path)
    return path


@pytest.fixture
def t2_path(tmp_path):
    path = tmp_path / 't2.model'
    torch.save(small_model(num_interactions=2), path)
    return path


def test_architecture_resolution_and_reasons(t1_path, t2_path):
    from erstream.models import load_model
    t1, _ = load_model(t1_path, precision='fp64', cueq=False, device='cpu')
    t2, _ = load_model(t2_path, precision='fp64', cueq=False, device='cpu')
    assert architecture(t1) == ('one_hop', 'one-hop receiver-local model (receptive_hops == 1)')
    method, reason = architecture(t2)
    assert method == 'multi_hop' and 'receptive_hops=2' in reason
    assert resolve(t1) == architecture(t1)
    assert resolve(t1, 'one_hop')[0] == 'one_hop' and resolve(t1, 'multi_hop')[0] == 'multi_hop'
    for unknown in ('unknown', None):
        with pytest.raises(ValueError, match='pair_schedule must be one of'):
            resolve(t1, unknown)
    assert 'architecture method: one_hop' in resolve(t1, 'multi_hop')[1]
    with pytest.raises(ValueError, match='receptive_hops == 1'):
        resolve(t2, 'one_hop')
    # A locality declaration that no longer matches the model is refused, not silently degraded.
    t1._receptive_hops = 2
    from erstream.core.pair.first_order import select_schedule
    for request in ('auto', 'one_hop', 'multi_hop'):
        with pytest.raises(ValueError, match='declares receptive_hops=2'):
            resolve(t1, request)
        with pytest.raises(ValueError, match='declares receptive_hops=2'):
            select_schedule(request, t1)  # the TileSet/TiledPeriodic route


def test_auto_plan_records_reason(t1_path, t2_path):
    atoms = water_box(n_molecules=6, box=7.0)
    plan, _ = run(t1_path, atoms, 'auto', steps=1)
    assert plan['zstar_method'] == plan['pair_schedule'] == 'one_hop' and plan['requested_pair_schedule'] == 'auto'
    assert 'receptive_hops == 1' in plan['zstar_method_reason']
    plan, _ = run(t2_path, atoms, 'auto', steps=1)
    assert plan['zstar_method'] == 'multi_hop' and 'receptive_hops=2' in plan['zstar_method_reason']
    plan, _ = run(t1_path, atoms, 'multi_hop', steps=1)
    assert plan['zstar_method'] == 'multi_hop' and plan['requested_pair_schedule'] == 'multi_hop'
    assert plan['zstar_method_reason'].startswith('explicit request')


@pytest.mark.parametrize('case', ['periodic', 'periodic_retain', 'open', 'slab', 'virial', 'compact'])
def test_auto_first_order_matches_general_fp64(t1_path, case):
    """T1 first-order (auto) equals general Z*(pair), forces, charges and energy to round-off."""
    options = {}
    atoms = water_box(displaced=case != 'open', pbc=case != 'open')
    if case == 'slab':
        atoms = water_box(displaced=False)
        positions = atoms.positions.copy()
        positions[:, :2] += np.random.RandomState(9).randint(-1, 2, size=(len(atoms), 2)) * 9.0  # leave the cell in-plane
        atoms = Atoms(atoms.get_chemical_symbols(), positions=positions,
                      cell=[[9., 0, 0], [0.3, 9., 0], [0, 0, 9.]], pbc=[True, True, False])
        atoms.info['total_charge'] = 0.0
        options['solver_kwargs'] = {'slab_open_axis_length': 40.0}
    if case == 'periodic_retain':
        options['response'] = 'retain'
    if case == 'virial':
        options['compute_virial'] = True
    if case == 'compact':
        options['execution_schedule'] = 'compact'
    plan_g, general = run(t1_path, atoms, 'multi_hop', **options)
    plan_f, auto = run(t1_path, atoms, 'auto', **options)
    assert plan_g['zstar_method'] == 'multi_hop'
    assert plan_f['zstar_method'] == 'one_hop'
    assert_exact(auto, general, label=f'{case}/')
    # Acoustic sum rule survives the schedule switch.
    torch.testing.assert_close(auto['pair'].sum(0), auto['charges'].sum() * torch.eye(3, dtype=torch.float64),
                               atol=1e-10, rtol=0)


@pytest.mark.parametrize('precision', ['mixed', 'fp32'])
def test_first_order_reduced_precision_vs_fp64(t1_path, precision):
    """Reduced-precision first-order and general schedules have comparable error vs the FP64 reference."""
    atoms = water_box()
    _, reference = run(t1_path, atoms, 'multi_hop', precision='fp64', steps=1)
    errors = {}
    for schedule in ('multi_hop', 'auto'):
        plan, out = run(t1_path, atoms, schedule, precision=precision, steps=1)
        if schedule == 'auto':
            assert plan['zstar_method'] == 'one_hop'
        errors[schedule] = (out['pair'] - reference['pair']).abs().max().item()
    print(precision, errors)
    assert errors['auto'] <= 1e-4
    assert errors['auto'] <= 10 * errors['multi_hop'] + 1e-12


def test_two_hop_auto_is_multi_hop_and_explicit_one_hop_refuses(t2_path):
    atoms = water_box(n_molecules=6, box=7.0)
    plan, _ = run(t2_path, atoms, 'auto', steps=1)
    assert plan['zstar_method'] == 'multi_hop'
    for name in ('one_hop',):
        with pytest.raises(ValueError, match='receptive_hops == 1'):
            run(t2_path, atoms, name, steps=1)


def test_force_only_build_uses_first_order_for_on_demand_born(t1_path):
    """Born may be requested per call (next_born), so auto resolves at build without compute_born."""
    atoms = water_box()
    out = {}
    for schedule in ('multi_hop', 'auto'):
        ev = build_evaluator(t1_path, atoms, devices=['cpu'], cueq=False, precision='fp64', tiles=2,
                             compute_born=False, pair_schedule=schedule, mesh_spacing=1.5, spline_order=4,
                             warmup=False)
        try:
            assert ev.plan['zstar_method'] == ('multi_hop' if schedule == 'multi_hop' else 'one_hop')
            _, force = ev(torch.tensor(atoms.positions))
            ev.next_born = True
            _, force_born = ev(torch.tensor(atoms.positions))
            out[schedule] = (force.clone(), force_born.clone(),
                             torch.as_tensor(np.asarray(ev.ev.results['born'])).clone())
        finally:
            ev.close()
    assert torch.equal(out['auto'][0], out['multi_hop'][0])  # force-only calls are bitwise unchanged
    torch.testing.assert_close(out['auto'][1], out['multi_hop'][1], atol=1e-12, rtol=0)
    torch.testing.assert_close(out['auto'][2], out['multi_hop'][2], atol=1e-10, rtol=0)


@pytest.mark.multi_gpu
@pytest.mark.parametrize('periodic', [True, False])
def test_first_order_two_gpus_matches_general(t1_path, periodic):
    """Two-rank first-order (auto) equals the general schedule at FP64."""
    if torch.cuda.device_count() < 2:
        pytest.skip('requires two CUDA devices')
    atoms = water_box(n_molecules=40, box=12.0, displaced=periodic, pbc=periodic)
    outs = {}
    for schedule in ('multi_hop', 'auto'):
        ev = build_evaluator(t1_path, atoms, devices=[0, 1], cueq=False, precision='fp64', tiles=(2, 2, 1),
                             compute_born=True, pair_schedule=schedule, response='recompute',
                             mesh_spacing=1.5, spline_order=4, warmup=False, memory_probe=False)
        try:
            assert ev.plan['zstar_method'] == ('multi_hop' if schedule == 'multi_hop' else 'one_hop')
            for _ in range(2):
                energy, force = ev(torch.tensor(atoms.positions, device='cuda:0'))
            outs[schedule] = dict(energy=torch.as_tensor(energy).detach().cpu(), forces=force.detach().cpu().clone(),
                                  charges=torch.as_tensor(ev.ev.results['charge']).detach().cpu().clone(),
                                  pair=torch.as_tensor(ev.ev.results['born']).detach().cpu().clone())
        finally:
            ev.close()
    assert_exact(outs['auto'], outs['multi_hop'], label=f'2gpu/{periodic}/')


def _slab_atoms():
    atoms = water_box(displaced=False)
    positions = atoms.positions.copy()
    positions[:, :2] += np.random.RandomState(9).randint(-1, 2, size=(len(atoms), 2)) * 9.0
    atoms = Atoms(atoms.get_chemical_symbols(), positions=positions,
                  cell=[[9., 0, 0], [0.3, 9., 0], [0, 0, 9.]], pbc=[True, True, False])
    atoms.info['total_charge'] = 0.0
    return atoms


@pytest.mark.parametrize('case', ['periodic', 'periodic_retain', 'open', 'slab', 'virial'])
def test_stream_one_hop_matches_stored_and_multi_hop_fp64(t1_path, case):
    """Streamed one_hop equals stored one_hop and streamed multi_hop to FP64 round-off.

    Periodic cases displace atoms out of the cell by whole lattice vectors (owner-frame unrolling).
    """
    options = {}
    atoms = water_box(displaced=case != 'open', pbc=case != 'open')
    if case == 'slab':
        atoms = _slab_atoms()
        options['solver_kwargs'] = {'slab_open_axis_length': 40.0}
    if case == 'periodic_retain':
        options['response'] = 'retain'
    if case == 'virial':
        options['compute_virial'] = True
    plan_s, streamed = run(t1_path, atoms, 'auto', topology='stream', **options)
    assert plan_s['zstar_method'] == 'one_hop' and plan_s['topology'] == 'stream'
    assert 'receptive_hops == 1' in plan_s['zstar_method_reason']
    _, stored = run(t1_path, atoms, 'auto', **options)
    _, multi = run(t1_path, atoms, 'multi_hop', topology='stream', **options)
    assert_exact(streamed, stored, label=f'stream-vs-stored/{case}/')
    assert_exact(streamed, multi, label=f'stream-one-vs-multi/{case}/')
    torch.testing.assert_close(streamed['pair'].sum(0),
                               streamed['charges'].sum() * torch.eye(3, dtype=torch.float64), atol=1e-10, rtol=0)


@pytest.mark.parametrize('precision', ['mixed', 'fp32'])
def test_stream_one_hop_reduced_precision_vs_fp64(t1_path, precision):
    atoms = water_box()
    _, reference = run(t1_path, atoms, 'multi_hop', precision='fp64', steps=1)
    errors = {}
    for topology in ('stored', 'stream'):
        plan, out = run(t1_path, atoms, 'auto', precision=precision, steps=1, topology=topology)
        assert plan['zstar_method'] == 'one_hop'
        errors[topology] = (out['pair'] - reference['pair']).abs().max().item()
    print(precision, errors)
    assert errors['stream'] <= 1e-4
    assert errors['stream'] <= 10 * errors['stored'] + 1e-12


def test_stream_explicit_methods(t1_path, t2_path):
    """Explicit one_hop runs streamed; T2 streams multi_hop and refuses one_hop."""
    atoms = water_box(n_molecules=6, box=7.0)
    for name in ('one_hop',):
        plan, _ = run(t1_path, atoms, name, steps=1, topology='stream')
        assert plan['zstar_method'] == 'one_hop'
    plan, _ = run(t2_path, atoms, 'auto', steps=1, topology='stream')
    assert plan['zstar_method'] == 'multi_hop'
    with pytest.raises(ValueError, match='receptive_hops == 1'):
        run(t2_path, atoms, 'one_hop', steps=1, topology='stream')


def test_streamed_tile_proof_is_per_build(t1_path):
    """Each streamed one-hop tile carries its own validated topology; a mutated tile is refused."""
    from erstream.core.tiles import TileSet
    from erstream.models import load_model
    eng, _ = load_model(t1_path, precision='fp64', cueq=False, device='cpu')
    atoms = water_box()
    r = torch.tensor(atoms.positions)
    cell = torch.tensor(atoms.cell.array)
    ts = TileSet(eng, eng.get_rcut(), eng.receptive_hops, True, topology='stream')
    assert ts.pair_schedule == 'one_hop'  # 'auto' resolves from the architecture at every level
    lookup = {int(z): i for i, z in enumerate(eng.model.atomic_numbers)}
    ts.nt = torch.tensor([lookup[int(z)] for z in atoms.numbers])
    owners = list(torch.arange(len(r)).split(len(r) // 2 + 1))
    ts.rebuild(r, cell, 2.0, owners, True)
    ts.r = r
    tile = ts.tiles.build(0)
    proof = ts._pair_topologies[id(tile)]
    proof.check(tile, ts.hops)
    tile.s = tile.s.clone()
    with pytest.raises(RuntimeError, match='validated topology changed'):
        proof.check(tile, ts.hops)


def test_cli_plan_records_and_validates_method(t1_path, t2_path):
    """The dry-run plan resolves the same method as the evaluator, also on the explicit-tiles path."""
    from erstream.cli import print_plan
    atoms = water_box(n_molecules=6, box=7.0)
    cfg = dict(model=str(t1_path), evaluator=dict(devices=['cpu'], cueq=False, precision='fp64', tiles=2), run={})
    plan = print_plan(cfg, atoms)
    assert plan['zstar_method'] == 'one_hop' and 'receptive_hops == 1' in plan['zstar_method_reason']
    cfg = dict(model=str(t2_path), evaluator=dict(devices=['cpu'], cueq=False, precision='fp64', tiles=2,
                                                  pair_schedule='one_hop'), run={})
    with pytest.raises(ValueError, match='receptive_hops == 1'):
        print_plan(cfg, atoms)
