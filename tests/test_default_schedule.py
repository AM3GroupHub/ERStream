# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""execution_schedule='auto': resolution rules, plan records and compact/general parity (CPU)."""
import json

import pytest
import torch
from ase import Atoms

from erstream import build_evaluator
from erstream.core.pair.compact import resolve
from test_model_pipeline import model_path, small_model  # noqa: F401


ELIGIBLE = dict(has_long_range=True, pbc=(True, True, True), devices=1, efield=None, charge_filter=None,
                precision='mixed', report_terms=False, report_force_terms=False, pair_schedule='multi_hop',
                cuda_graphs=False)


def test_resolution_rules(monkeypatch):
    assert resolve('auto', **ELIGIBLE)[0] == 'compact'
    for schedule in ('general', 'compact'):
        assert resolve(schedule, **dict(ELIGIBLE, devices=4)) == (schedule, f'explicit execution_schedule={schedule}')
    for change, reason in [
            (dict(has_long_range=False), 'short-range'), (dict(pbc=(True, True, False)), 'fully periodic'),
            (dict(pbc=(False,) * 3), 'fully periodic'), (dict(devices=2), 'one device'),
            (dict(efield=[0., 0., .1]), 'electric field'), (dict(charge_filter=object()), 'unfiltered charges'),
            (dict(precision='fp32'), 'fp32'), (dict(report_terms=True), 'report_terms'),
            (dict(report_force_terms=True), 'report_force_terms'), (dict(pair_schedule='analytic'), 'analytic'),
            (dict(cuda_graphs=True), 'cuda_graphs')]:
        schedule, why = resolve('auto', **dict(ELIGIBLE, **change))
        assert schedule == 'general' and reason in why, change
    for variable in ('ERS_T2_LAUNCHES', 'LEAN_PME_FP32', 'LEAN_PME_SMOOTH'):
        with monkeypatch.context() as scoped:
            scoped.setenv(variable, '1')
            schedule, why = resolve('auto', **ELIGIBLE)
            assert schedule == 'general' and variable in why
    with pytest.raises(ValueError, match='auto, general or compact'):
        resolve('fast', **ELIGIBLE)


def water(pbc=True):
    atoms = Atoms('OHHOHH', positions=[[.2, .3, .4], [23.5, .4, .3], [.4, 1.2, .5],
                  [11.8, 12., 12.], [12.6, 12., 12.], [11.6, 12.8, 12.]],
                  cell=[[24., 0., 0.], [1., 24., 0.], [.5, .7, 24.]], pbc=pbc)
    atoms.info['total_charge'] = .25
    return atoms


def build(path, atoms, schedule, **kw):
    options = dict(devices=['cpu'], cueq=False, precision='mixed', tiles=2, response='recompute',
                   bucket_policy='legacy', warmup=False, compute_born=True, compute_virial=all(atoms.pbc),
                   spline_order=4, solver_kwargs={'near_backend': 'cpu'}, execution_schedule=schedule)
    options.update(kw)
    return build_evaluator(path, atoms, **options)


@pytest.mark.parametrize('pbc,expected', [(True, 'compact'), (False, 'general')])
def test_default_plan_records(model_path, pbc, expected):
    ev = build(model_path, water(pbc), 'auto', tiles=1)
    try:
        assert ev.plan['requested_execution_schedule'] == 'auto'
        assert ev.plan['execution_schedule'] == expected
        assert (expected == 'compact') is ev.plan['execution_schedule_reason'].startswith('eligible')
        assert getattr(ev.ev, 'explicit_pme', False) is (expected == 'compact')
    finally:
        ev.close()


@pytest.mark.parametrize('options,reason', [
    (dict(efield=[0., 0., .01], compute_virial=False), 'electric field'),
    (dict(precision='fp32'), 'fp32'),
    (dict(report_terms=True), 'report_terms')])
def test_default_falls_back_with_reason(model_path, options, reason):
    ev = build(model_path, water(), 'auto', **options)
    try:
        assert ev.plan['execution_schedule'] == 'general'
        assert reason in ev.plan['execution_schedule_reason']
    finally:
        ev.close()


def run(ev, atoms, born_once=False):
    rows = []
    for step, offset in enumerate((0., .001, .002)):
        if born_once:
            ev.next_born = step == 1
        if step == 2 and all(atoms.pbc):
            ev.set_cell(atoms.cell.array * 1.01)  # fixed mesh: NPT-style cell change
        e, f = ev(torch.tensor((atoms.positions + offset) * (1.01 if step == 2 and all(atoms.pbc) else 1.)))
        row = dict(energy=torch.as_tensor(e).clone(), force=torch.as_tensor(f).clone())
        if ev.results.get('born') is not None:
            row['born'] = torch.as_tensor(ev.results['born']).clone()
        if ev.virial is not None:
            row['virial'] = torch.tensor(ev.virial)
        rows.append(row)
    return rows


@pytest.mark.parametrize('layers', [1, 2])
@pytest.mark.parametrize('topology', ['stored', 'stream'])
@pytest.mark.parametrize('born_once', [False, True])
def test_compact_default_matches_general(tmp_path, layers, topology, born_once):
    """Default kernels on both sides; compact energy/forces/Z* identical, virial to FP64 round-off."""
    path = tmp_path / 'tiny.model'
    torch.save(small_model(layers), path)
    atoms = water()
    results = {}
    for schedule in ('general', 'auto'):
        ev = build(path, atoms, schedule, topology=topology, compute_born=not born_once,
                   pme_chunk_bytes=1 << 20)
        try:
            assert ev.plan['kernels_defaulted']
            assert ev.plan['execution_schedule'] == ('general' if schedule == 'general' else 'compact')
            results[schedule] = run(ev, atoms, born_once)
        finally:
            ev.close()
    errors = {}
    for ref, new in zip(results['general'], results['auto']):
        assert set(ref) == set(new)
        for key in ref:
            if key == 'virial':
                rel = float((ref[key] - new[key]).abs().max() / ref[key].abs().max())
                errors[key] = max(errors.get(key, 0.), rel)
                assert rel <= 1e-12, rel
            else:
                assert torch.equal(ref[key], new[key]), key
    print(json.dumps(dict(layers=layers, topology=topology, born_once=born_once, virial_rel=errors.get('virial'))))


def test_cli_md_records_defaults(model_path, tmp_path):
    from erstream.cli import run as run_cli
    atoms = water()
    cfg = dict(model=str(model_path), output=str(tmp_path / 'npt'),
               evaluator=dict(devices=['cpu'], precision='mixed', cueq=False, tiles=2, mesh_spacing=.75,
                              spline_order=4, solver_kwargs={'near_backend': 'cpu'}),
               run=dict(mode='npt', steps=2, dt_fs=.001, log_every=1, checkpoint_every=1,
                        pressure_au=1e-5, pdamp_fs=1000, cell='isotropic', thermostat='nhc', born_every=1))
    cfg['_assigned_devices'] = ['cpu']
    assert run_cli(cfg, atoms.copy(), {}) in (0, 2)
    plan = json.loads((tmp_path / 'npt' / 'plan.json').read_text())
    assert plan['execution_schedule'] == 'compact' and plan['requested_execution_schedule'] == 'auto'
    assert set(plan['kernels_config']) == {'compiled_epilogues'}
    cfg['run'].update(resume=True, steps=3)
    assert run_cli(cfg, atoms.copy(), {}) == 0
