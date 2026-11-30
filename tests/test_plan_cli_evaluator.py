# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase import Atoms

from erstream.cli import read_config
from erstream.evaluator import ERStreamEvaluator, resolve_devices
from erstream.plan import plan_tiles


def test_planner_memory_model():
    r = np.arange(60).reshape(20, 3) * 0.1
    k, report = plan_tiles(r, None, rc=0.3, hops=2, skin=0.1, gpus=1, precision='mixed', device='cpu',
                           total_memory=12e9)
    assert k == 2 and report['choice'] == 2
    assert report['candidates'][0]['virial_bytes'] == 0
    _, with_virial = plan_tiles(r, None, rc=0.3, hops=2, skin=0.1, gpus=1, precision='mixed',
                               device='cpu', total_memory=12e9, compute_virial=True)
    assert with_virial['candidates'][0]['virial_bytes'] > 0
    with pytest.raises(RuntimeError, match='no tile count fits'):
        plan_tiles(r, None, rc=0.3, hops=2, skin=0.1, gpus=1, precision='fp64', device='cpu', total_memory=1e9)


@pytest.mark.parametrize('bad', ['model: a', '[]', 'model: a\ninput: b\nrun: {mode: bad}',
                                'model: a\ninput: b\nevaluator: {typo: 1}'])
def test_bad_config(tmp_path, bad):
    p = tmp_path / 'config.yaml'; p.write_text(bad)
    with pytest.raises(ValueError):
        read_config(p)


def test_config(tmp_path):
    p = tmp_path / 'config.yaml'
    p.write_text('model: m.model\ninput: system.xyz\nrun: {mode: nve, steps: 12}\n')
    cfg = read_config(p)
    assert cfg['model'] == str(tmp_path / 'm.model')
    assert cfg['run']['steps'] == 12


def test_evaluator_interface():
    from mace_er.nvalchemi.md import _check_atoms, _check_evaluator
    model = torch.nn.Linear(1, 1)
    model.atomic_numbers = [1]
    engine = SimpleNamespace(model=model, get_type_map=lambda: ['H'])
    class Backend:
        efield = None
        eps_inf = 1.0
        total_charge = 0.0
        rebuilds = 2
        def __call__(self, r):
            self.results = {'charge': torch.zeros(len(r)), 'raw_charge': torch.zeros(len(r))}
            return 1., torch.ones_like(r)
    atoms = Atoms('H2', positions=[[0, 0, 0], [1, 0, 0]], cell=[12]*3, pbc=True)
    ev = ERStreamEvaluator(engine, atoms, Backend())
    _check_evaluator(ev); _check_atoms(ev, atoms)
    ptr = ev.forces.data_ptr()
    e, f = ev(torch.tensor(atoms.positions))
    assert e == 1 and ptr == f.data_ptr() and ev.calls == 1
    assert ev.rebuilds == 2 and ev.cell_version == 0
    assert ev.charge_sign_setting == "auto" and ev.head is None
    np.testing.assert_equal(ev.masses(), atoms.get_masses())
    ev.set_cell(atoms.cell.array); ev.set_cell_device(torch.tensor(atoms.cell.array))
    with pytest.raises(ValueError): ev.set_cell(atoms.cell.array * 2)
    ev.set_compute_virial(True)
    assert ev.compute_virial
    ev.efield = [0., 0., 0.]
    with pytest.raises(ValueError): ev.set_compute_virial(True)
    ev.efield = None
    ev.isolated = True
    with pytest.raises(ValueError): ev.set_compute_virial(True)
    ev.set_compute_virial(False)
    ev.clear_results()
    assert not ev.results and torch.isnan(ev.forces).all()


@pytest.mark.parametrize('bad', [0, [], [0, 0], ['cpu', 'cpu'], 'bogus'])
def test_devices_rejected(bad):
    with pytest.raises(ValueError): resolve_devices(bad)


def test_combined_planner_npt_config(tmp_path):
    path = tmp_path / 'combined.yaml'
    path.write_text('model: m\ninput: a.xyz\nreplicas: 2\n'
                    'evaluator: {planner: probe, probe_calls: 2, objective: throughput, '
                    'compute_virial: true, mesh_spacing_tolerance: 0.05}\n'
                    'run: {mode: npt, cell: isotropic, pressure_au: 0.00001, pdamp_fs: 1000}\n')
    cfg = read_config(path)
    assert cfg['replicas'] == 2
    assert cfg['evaluator']['compute_virial'] and cfg['evaluator']['planner'] == 'probe'
    assert cfg['run']['mode'] == 'npt'
