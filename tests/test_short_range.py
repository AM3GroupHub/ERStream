# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Real SR MACE checkpoints, compared with the independent plain MACE calculator."""
import json

import numpy as np
import pytest
import torch
from ase import Atoms

from erstream import build_evaluator
from erstream.models import load_model


def sr_model(layers):
    import mace_er  # noqa: F401
    from e3nn import o3
    from mace import modules
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(47)
    return modules.ScaleShiftMACE(
        r_max=4., num_bessel=4, num_polynomial_cutoff=5, max_ell=1,
        interaction_cls=modules.interaction_classes['RealAgnosticResidualInteractionBlock'],
        interaction_cls_first=modules.interaction_classes['RealAgnosticResidualInteractionBlock'],
        num_interactions=layers, num_elements=2, hidden_irreps=o3.Irreps('4x0e + 4x1o'),
        MLP_irreps=o3.Irreps('4x0e'), atomic_energies=np.array([[.2, -1.]]), avg_num_neighbors=3.,
        atomic_numbers=[1, 8], correlation=2, gate=modules.gate_dict['silu'], radial_MLP=[4, 4],
        radial_type='bessel', heads=['Default'], atomic_inter_scale=[1.3], atomic_inter_shift=[.1],
    ).double().eval()


@pytest.fixture(params=[1, 2])
def sr_path(request, tmp_path):
    path = tmp_path / 'sr.model'
    torch.save(sr_model(request.param), path)
    return path


def geometry(periodic):
    # Cross both tile and periodic boundaries; two separated local environments.
    return Atoms('HOHHOH', positions=[[.2, .3, .4], [23.5 if periodic else -.5, .4, .3],
                  [1.2, .7, .6], [2.8, 1.1, .8], [11.9, 12., 12.], [12.8, 12.3, 12.2]],
                 cell=[24]*3, pbc=periodic)


@pytest.mark.parametrize('periodic', [True, False])
@pytest.mark.parametrize('response', ['retain', 'recompute'])
def test_sr_equivalence(sr_path, periodic, response, monkeypatch):
    from mace.calculators import MACECalculator
    from erstream.solvers import lr_global
    from erstream.solvers.freespace.term import FFTIsolatedTerm
    from mace_er.lr.term import LongRangeEnergy
    def forbidden(*args, **kwargs):
        raise AssertionError('SR must never construct or evaluate electrostatics')
    monkeypatch.setattr(lr_global, 'long_range_global', forbidden)
    monkeypatch.setattr(FFTIsolatedTerm, '__init__', forbidden)
    monkeypatch.setattr(LongRangeEnergy, '__init__', forbidden)
    atoms = geometry(periodic)
    atoms.calc = MACECalculator(models=sr_model(int(torch.load(sr_path, weights_only=False).num_interactions)),
                                device='cpu', default_dtype='float64')
    ref_e, ref_f = atoms.get_potential_energy(), atoms.get_forces()
    ref_stress = atoms.get_stress(voigt=False) if periodic else None
    for tiles in [1, 2]:
        ev = build_evaluator(sr_path, atoms, devices=['cpu'], cueq=False, precision='fp64',
                             tiles=tiles, response=response, compute_virial=periodic, warmup=False)
        try:
            energy, force = ev(torch.tensor(atoms.positions))
            np.testing.assert_allclose(energy, ref_e, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(force, ref_f, rtol=1e-10, atol=1e-12)
            if periodic:
                np.testing.assert_allclose(ev.stress, ref_stress, rtol=1e-10, atol=1e-14)
            errors = [abs(energy-ref_e)/max(abs(ref_e),1e-30),
                      np.linalg.norm(force.numpy()-ref_f)/max(np.linalg.norm(ref_f),1e-30)]
            if periodic:
                errors.append(np.linalg.norm(ev.stress-ref_stress)/max(np.linalg.norm(ref_stress),1e-30))
            print('SR relative E/F/stress:', errors)
            assert max(errors) <= 1e-10
            assert not ev.plan['long_range'] and ev.plan['alpha_inverse_A'] is None
            assert ev.ev.term is None
            assert ev.results['charge'] is ev.results['raw_charge'] is ev.results['dE_dq'] is None
            assert ev.results['energy_long_range'] == 0
            assert ev.ev.tileset().fwd.state == 'off'
            # Reuse and rebuild both take the same SR branch.
            e2, f2 = ev(torch.tensor(atoms.positions))
            assert e2 == energy and torch.equal(f2, force)
            ev.next_born = True
            with pytest.raises(ValueError, match='short-range.*Born'):
                ev(torch.tensor(atoms.positions))
        finally:
            ev.close()


def test_sr_loader_and_refusals(sr_path, monkeypatch):
    from erstream.core.tiled import TiledIsolated
    from erstream.core.tiles import TileSet
    from erstream.multigpu.periodic import ProcTiledPeriodic
    from erstream.multigpu.isolated import ProcTiledIsolated2
    eng, meta = load_model(sr_path, device='cpu', cueq=False, precision='fp64')
    assert not meta['long_range'] and meta['alpha_inverse_A'] is None
    assert 'no `long_range` block' in meta['no_long_range_reason']
    import erstream.cli as cli
    def cpu_evaluator(*args, **opts):
        return build_evaluator(*args, **dict(opts, devices=['cpu']))
    monkeypatch.setattr(cli, 'build_evaluator', cpu_evaluator)
    report = cli.gate(dict(model=str(sr_path), evaluator=dict(cueq=False, tiles=2, warmup=False)),
                      geometry(True), devices=1)
    assert report['status'] == 'PASS' and 'max_dq_e' not in report
    assert 'Charge comparison skipped' in report['diagnostics_note']

    for opts in [dict(compute_born=True), dict(efield=[0, 0, 0])]:
        with pytest.raises(ValueError, match='short-range.*Born'):
            build_evaluator(sr_path, geometry(True), devices=['cpu'], cueq=False, tiles=2, **opts)
    for opts in [dict(prune=True), dict(layered=True)]:
        with pytest.raises(ValueError, match='short-range.*pruning/layered'):
            TiledIsolated(eng, meta, **opts)
    with pytest.raises(ValueError, match='short-range.*pruning'):
        TileSet(eng, 4., eng.receptive_hops, prune=True)
    for cls, args in [(ProcTiledIsolated2, ()), (ProcTiledPeriodic, (np.eye(3)*24,))]:
        with pytest.raises(ValueError, match='short-range multi-GPU'):
            cls(eng, meta, *args, gpus=2, cfg={}, **({'lr_term': None} if args else {}))


def test_sr_ase(sr_path):
    from erstream.ase import ERStreamCalculator
    from ase.calculators.calculator import PropertyNotImplementedError
    atoms = geometry(True)
    atoms.calc = ERStreamCalculator(sr_path, devices=['cpu'], cueq=False, precision='fp64', tiles=2, warmup=False)
    try:
        assert np.isfinite(atoms.get_potential_energy())
        assert np.isfinite(atoms.get_forces()).all()
        assert np.isfinite(atoms.get_stress()).all()
        with pytest.raises(PropertyNotImplementedError):
            atoms.get_charges()
    finally:
        atoms.calc.close()


def test_sr_staged_cli(sr_path, tmp_path):
    from erstream.cli import run_stages
    cfg = dict(model=str(sr_path), output=str(tmp_path/'staged'),
               evaluator=dict(devices=['cpu'], cueq=False, precision='fp64', tiles=2, warmup=False),
               run=dict(steps=2, dt_fs=.001, seed=83, log_every=1, frame_every=1, checkpoint_every=1),
               stages=[dict(name='relax', mode='minimize', steps=1, fmax=1e-15),
                       dict(name='langevin', mode='nvt', steps=3)])
    atoms = geometry(True)
    assert run_stages(cfg, atoms, dict(solute_indices=[0, 1, 2])) == 0
    for stage in ['relax', 'langevin']:
        path = tmp_path/'staged'/stage
        plan = json.loads((path/'plan.json').read_text())
        assert not plan['long_range']
        assert 'geometry diagnostics retained' in plan['diagnostics_note']
        assert (path/'COMPLETE').exists()
    rows = [json.loads(line) for line in (tmp_path/'staged/langevin/thermo.jsonl').read_text().splitlines()]
    assert [row['step'] for row in rows] == [0, 1, 2, 3]
    assert 'backbone_RMSD_A' in rows[-1]
    assert len(list((tmp_path/'staged/langevin').glob('frame-*.extxyz'))) == 4


@pytest.mark.gpu
def test_sr_cueq(sr_path):
    if not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    atoms = geometry(True)
    outputs = []
    for cueq in [False, True]:
        ev = build_evaluator(sr_path, atoms, devices=['cuda:0'], cueq=cueq, precision='fp64',
                             tiles=2, compute_virial=True, warmup=False, response='recompute')
        try:
            e, f = ev(torch.tensor(atoms.positions, device='cuda:0'))
            outputs.append((e, f.cpu().numpy(), ev.stress.copy()))
        finally:
            ev.close()
    for actual, reference in zip(outputs[1], outputs[0]):
        np.testing.assert_allclose(actual, reference, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize('periodic', [False, True])
def test_sr_auto_planner(sr_path, monkeypatch, periodic):
    from types import SimpleNamespace
    from erstream.cli import print_plan
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(name='B200', total_memory=80e9))
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda _: (80e9, 80e9))
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    atoms = geometry(periodic)
    ev = build_evaluator(sr_path, atoms, devices=['cpu'], cueq=False, precision='fp64',
                         planner='model', compute_virial=periodic, warmup=False)
    try:
        ev(torch.tensor(atoms.positions))
        assert not ev.plan['long_range']
        assert ev.plan['mesh_dimensions'] is None
        assert all(c['solver_bytes'] == 0 and c['isolated'] is None for c in ev.plan['candidates'])
        cfg = dict(model=str(sr_path), evaluator=dict(devices=['cpu'], cueq=False, precision='fp64'), run={})
        plan = print_plan(cfg, atoms)
        assert not plan['long_range'] and plan['alpha_inverse_A'] is None
        assert plan['choice']['solver_bytes'] == 0
        cfg['evaluator']['tiles'] = 2
        assert not print_plan(cfg, atoms)['long_range']
    finally:
        ev.close()


def test_sr_mixed_loader(sr_path):
    engine, meta = load_model(sr_path, precision='mixed', device='cpu', cueq=False)
    assert next(engine.model.node_embedding.parameters()).dtype == torch.float32
    assert next(engine.model.readouts.parameters()).dtype == torch.float64
    assert meta['alpha_inverse_A'] is None
    ev = build_evaluator(sr_path, geometry(True), devices=['cpu'], cueq=False,
                         precision='mixed', tiles=2, warmup=False)
    try:
        e, f = ev(torch.tensor(geometry(True).positions))
        assert np.isfinite(e) and bool(torch.isfinite(f).all())
    finally:
        ev.close()


def test_explicitly_disabled_lr_head(tmp_path):
    from test_model_pipeline import small_model
    model = small_model()
    # Use the checkpoint's head policy, rather than dropping an LR block.
    model.lr_settings.heads_enabled = {'Default': False}
    path = tmp_path/'disabled.model'
    torch.save(model, path)
    engine, meta = load_model(path, device='cpu', precision='fp64', cueq=False)
    assert not engine.has_long_range and not meta['long_range']
    assert 'switched off' in meta['no_long_range_reason']
    ev = build_evaluator(path, geometry(True), devices=['cpu'], cueq=False,
                         precision='fp64', tiles=2, warmup=False)
    try:
        e, f = ev(torch.tensor(geometry(True).positions))
        assert np.isfinite(e) and bool(torch.isfinite(f).all())
        assert ev.results['charge'] is None and ev.ev.term is None
    finally:
        ev.close()


@pytest.mark.parametrize('options', [dict(pair_schedule='one_hop'),
                                     dict(cuda_graphs=True), dict(execution_schedule='compact')])
def test_sr_rejects_lr_performance_schedules(sr_path, options):
    with pytest.raises(ValueError, match='short-range'):
        build_evaluator(sr_path, geometry(True), devices=['cpu'], precision='fp64', cueq=False,
                         tiles=2, warmup=False, **options)
