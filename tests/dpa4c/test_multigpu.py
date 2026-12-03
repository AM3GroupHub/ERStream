# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""CPU queue ranks over real DPA4C, with a dense CPU neighbor-list fixture.

The test-only list replaces the CUDA search, not the model, projection, PME,
charge adjoint, pair-BEC or worker protocol. CUDA/native arithmetic is pending.
"""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from ase import Atoms

from erstream.backends.dpa4c import backend
from erstream.backends.dpa4c.multigpu import LocalPartition, SpatialRanks, selected_devices


class DenseCPUList:
    def __init__(self, n, cutoff, device, *, targets=None, cell=None, **kwargs):
        assert str(device) == 'cpu' and cell is None
        self.n, self.cutoff = n, cutoff
        self.targets = torch.arange(n) if targets is None else targets.long()

    def search(self, nodes):
        distance = torch.linalg.vector_norm(nodes[self.targets, None, :] - nodes[None, :, :], dim=-1)
        dst, src = torch.where((distance > 1e-10) & (distance < self.cutoff))
        self.index = torch.stack([src, self.targets[dst]])

    def graph(self, node_coord, strain=None, *, dtype=None, **kwargs):
        from deepmd.dpmodel.utils.neighbor_graph.graph import NeighborGraph
        src, dst = self.index
        vec = node_coord[0, src] - node_coord[0, dst]
        if strain is not None:
            vec = vec @ strain.T
        return NeighborGraph(n_node=torch.tensor([self.n]), edge_index=self.index,
            edge_vec=vec.to(dtype), edge_mask=torch.ones(len(src), dtype=torch.bool))


def model_fixture():
    import deepmd_lr  # noqa: F401 - register the pinned model plugin
    from deepmd.pt_expt.model.get_model import get_model
    torch.manual_seed(1729)
    model = get_model(dict(type='dp_lr', type_map=['O', 'H'],
        descriptor=dict(type='dpa4c', rcut=3.0, channels=8, lmax=2, basis_type='bessel',
                        n_radial=4, radial_modes=2, precision='float64', seed=42),
        fitting_net=dict(neuron=[8, 8], activation_function='silu', precision='float64', seed=42),
        long_range=dict(charge_net=dict(neuron=[8, 8], activation_function='silu', precision='float64', seed=7),
                        reciprocal=dict(alpha=0.4, mesh_dimensions=[8, 8, 8], spline_order=4))))
    # DeePMD defaults to CUDA on GPU hosts; this queue harness is explicitly CPU.
    model = model.to('cpu').eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def cpu_local(rank, cfg):
    from deepmd_lr.nvalchemi import driver
    driver.GpuNeighborList = DenseCPUList
    return LocalPartition(model_fixture(), 'cpu', cfg['atype'], cfg['charge_spin'])


def failed_local(rank, cfg):
    if rank == 1:
        raise RuntimeError('injected DPA rank failure')
    return cpu_local(rank, cfg)


class BrokenReverse(LocalPartition):
    def reverse(self, *args):
        raise RuntimeError('injected reverse failure')


def broken_reverse_local(rank, cfg):
    local = cpu_local(rank, cfg)
    if rank == 1:
        local.__class__ = BrokenReverse
    return local


def water():
    # Across x/y faces, with nonzero off-diagonal pair-BEC components.
    oxygen = np.array([[0.2, 0.3, 1.0], [7.3, 6.9, 1.2], [3.7, 4.1, 4.5], [4.8, 2.0, 6.8]])
    coord = np.array([x + shift for x in oxygen for shift in ([0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0])])
    return coord, np.array([0, 1, 1] * 4), np.diag([8., 8., 8.])


def runtime(monkeypatch):
    pytest.importorskip('deepmd', reason='real DPA CPU replay requires the DPA runtime')
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / 'plugins/deepmd-lr'))
    from deepmd_lr.nvalchemi import driver
    monkeypatch.setattr(driver, 'GpuNeighborList', DenseCPUList)
    return driver


def config(atype, ranks):
    return dict(devices=['cpu'] * ranks, atype=atype, charge_spin=(1., 2.), eps_inf=4., skin=0.4,
                settings={'compress': False}, rank_timeout_s=60)


@pytest.mark.parametrize('cache_index', [0, 1])
def test_cpu_pme_refuses_cached_vectors_on_another_device(monkeypatch, cache_index):
    runtime(monkeypatch)
    from deepmd_lr.lr.term import LongRangeEnergy
    coord, _, cell = water()
    coord = torch.tensor(coord, dtype=torch.float64)[None]
    cell = torch.tensor(cell, dtype=torch.float64)[None]
    charge = torch.ones(coord.shape[:2], dtype=torch.float64)
    term = LongRangeEnergy(alpha=0.4, mesh_dimensions=[8, 8, 8], spline_order=4)
    term.set_k_vectors(cell)
    # A meta tensor exercises the device guard without needing a GPU or
    # handing an inaccessible CUDA pointer to a native CPU kernel.
    term._k_cache = tuple(t.to('meta') if i == cache_index else t
                          for i, t in enumerate(term._k_cache))
    with pytest.raises(ValueError, match='cached PME k-vectors.*device'):
        term(coord, charge, cell)
    term.set_k_vectors(cell)
    assert torch.isfinite(term(coord, charge, cell)).all()


@pytest.mark.parametrize('ranks', [1, 2, 4])
def test_water_real_dpa_fp64_queue_ranks(monkeypatch, ranks):
    driver = runtime(monkeypatch)
    coord, atype, cell = water()
    model = model_fixture()
    cfg = config(atype, ranks)
    ev = SpatialRanks(model, atype, cell, cfg, local_factory=cpu_local)
    processes = list(ev.procs)
    try:
        ev.compute_born = ev.compute_virial = True
        for step in range(3):
            moved = coord.copy()
            moved[1] += 0.01 if step == 1 else 0.7 if step == 2 else 0.
            if step == 2:
                moved[::3] += cell[0]  # image-invariant rebuilding
            ref = driver.evaluate_partitioned(model, moved, atype, cell,
                devices=['cpu'], compute_born=True, compute_virial=True,
                charge_spin=cfg['charge_spin'], eps_inf=cfg['eps_inf'],
                long_range_energy=ev.term)
            energy, force = ev(moved)
            torch.testing.assert_close(ev.results['charge'], ref['charge'], atol=2e-12, rtol=2e-12)
            torch.testing.assert_close(force, ref['force'], atol=2e-12, rtol=2e-12)
            assert energy == pytest.approx(float(ref['energy']), abs=2e-12, rel=2e-12)
            for key in ('charge', 'dE_dq', 'born_charge', 'virial', 'atom_energy'):
                torch.testing.assert_close(ev.results[key], ref[key], atol=2e-12, rtol=2e-12)
            assert ev.results['born_charge'].shape == (len(coord), 3, 3)
            torch.testing.assert_close(ev.results['charge'].sum(), torch.tensor(2., dtype=torch.float64))
        ev.compute_born = ev.compute_virial = False
        ev(coord)
        assert 'born_charge' not in ev.results and 'virial' not in ev.results
        assert ev.rebuilds == 3
        assert ev.last['ranks'] == ranks
    finally:
        ev.close()
    assert all(not process.is_alive() for process in processes)
    ev.close()
    with pytest.raises(RuntimeError, match='closed'):
        ev(coord)


def test_worker_failure_is_propagated_and_reaped(monkeypatch):
    runtime(monkeypatch)
    coord, atype, cell = water()
    import multiprocessing
    before = {p.pid for p in multiprocessing.active_children()}
    with pytest.raises(RuntimeError, match='injected DPA rank failure|exited'):
        SpatialRanks(model_fixture(), atype, cell, config(atype, 2), local_factory=failed_local)
    assert {p.pid for p in multiprocessing.active_children()} == before


@pytest.mark.parametrize('devices', [2, [0, 1], ['cuda:1', 'cuda:3']])
def test_explicit_multigpu_options_and_yaml(tmp_path, devices):
    from erstream.cli import read_config, validate_family_modes
    import yaml
    cfg = dict(model='unused.pt', input='water.xyz', evaluator=dict(model_family='dpa4c',
        devices=devices, precision='fp64', dpa4c=dict(execution='reference', compress=False)),
        run=dict(mode='nve', steps=1))
    path = tmp_path / 'run.yaml'
    path.write_text(yaml.safe_dump(cfg))
    loaded = read_config(path)
    assert validate_family_modes(loaded) == 'dpa4c'
    assert len(selected_devices(devices)) == 2


@pytest.mark.parametrize('options, message', [
    ({'devices': [0, 0]}, 'distinct'),
    ({'devices': ['cpu', 'cpu']}, 'CUDA'),
    ({'devices': 'all', 'dpa4c': {'multi_gpu': True}}, 'explicit'),
    ({'devices': 2, 'dpa4c': {'execution': 'optimized'}}, 'reference'),
    ({'devices': 2, 'precision': 'fp64'}, 'compress=false'),
    ({'devices': 2, 'dpa4c': {'native_artifact': 'unused'}}, 'single-GPU'),
    ({'devices': 2, 'dpa4c': {'rank_timeout_s': 901}}, 'rank_timeout'),
    ({'devices': 2, 'dpa4c': {'multi_gpu': 'yes'}}, 'boolean'),
    ({'devices': 2, 'comm': 'nccl'}, 'unknown'),
    ({'devices': 2, 'efield': [0.0, 0.0, 0.1]}, 'efield'),
])
def test_unsupported_combinations_refuse(options, message):
    resolved = dict(options)
    resolved['dpa4c'] = dict(execution='reference', **{}) | options.get('dpa4c', {})
    with pytest.raises(ValueError, match=message):
        backend.validate_options(resolved, require_artifact=False)


def test_geometry_and_plan_identity(monkeypatch, tmp_path):
    monkeypatch.setattr(backend, 'profile_identity', lambda *args: {'cpu': 'fixture'})
    model = tmp_path / 'model.pt'
    model.write_bytes(b'plan-only checkpoint')
    coord, _, cell = water()
    atoms = Atoms('OH2' * 4, positions=coord, cell=cell, pbc=True)
    plans = []
    for ranks in (1, 2, 4):
        options = dict(devices=ranks, precision='fp64', dpa4c=dict(execution='reference', compress=False, multi_gpu=True))
        plan = backend.describe_plan(model, atoms, options)
        plans.append(plan)
        assert plan['choice']['devices'] == ranks and plan['choice']['pme'] == 'root'
        assert plan['memory']['peak_concurrent_bytes'] is None
        assert plan['recipe']['multi_gpu']
    assert len({p['cache_key'] for p in plans}) == 3
    assert 'spatial-one-hop' in json.dumps(plans)
    with pytest.raises(ValueError, match='at least one'):
        backend.validate_options(dict(devices=13, dpa4c={'execution': 'reference'}), atoms=atoms)
    atoms.pbc = [True, True, False]
    with pytest.raises(ValueError, match='fully periodic'):
        backend.validate_options(dict(devices=2, dpa4c={'execution': 'reference'}), atoms=atoms)


def test_device_unavailability_never_falls_back(monkeypatch):
    coord, _, cell = water()
    atoms = Atoms('OH2' * 4, positions=coord, cell=cell, pbc=True)
    b = backend.DPABackend(dict(devices=2, dpa4c={'execution': 'reference'}))
    monkeypatch.setattr(backend, 'describe_plan', lambda *a, **kw: {})
    monkeypatch.setattr(backend, 'require_installed', lambda *a: None)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='no single-GPU fallback'):
        b.open('unused', atoms)
    assert b._closed


def test_reverse_worker_failure_closes_session(monkeypatch):
    runtime(monkeypatch)
    coord, atype, cell = water()
    ev = SpatialRanks(model_fixture(), atype, cell, config(atype, 2), local_factory=broken_reverse_local)
    try:
        with pytest.raises(RuntimeError, match='injected reverse failure|exited'):
            ev(coord)
        assert ev._closed and not ev.results
        assert all(not p.is_alive() for p in ev.procs)
    finally:
        ev.close()


def test_public_evaluator_routes_rank_config_and_receipt(monkeypatch):
    from erstream.backends.dpa4c import multigpu
    import erstream.runtime
    coord, atype, cell = water()
    atoms = Atoms('OH2' * 4, positions=coord, cell=cell, pbc=True)
    seen = []
    model = torch.nn.Linear(1, 1).double()
    model.get_type_map = lambda: ['O', 'H']
    class Ranks:
        def __init__(self, model, types, cell, cfg):
            seen.append(cfg)
            self.model, self.atype, self.cell = model, types, cell
            self.home, self.charge_spin, self.eps_inf = torch.device('cpu'), (0., 1.), 1.
            self.rebuilds, self.results, self.closed = 0, {}, False
            self.rank_receipts = {rank: {'device': dev} for rank, dev in enumerate(cfg['devices'])}
        def set_compute_virial(self, flag):
            self.compute_virial = flag
        def __call__(self, positions):
            force = torch.zeros_like(positions)
            self.results = dict(raw_charge=torch.zeros(len(positions), dtype=torch.float64),
                                charge=torch.zeros(len(positions), dtype=torch.float64), force=force)
            return 0., force
        def close(self):
            self.closed = True
    monkeypatch.setattr(multigpu, 'SpatialRanks', Ranks)
    monkeypatch.setattr(backend, 'describe_plan', lambda *args, **kw: {})
    monkeypatch.setattr(backend, 'require_installed', lambda *args: None)
    monkeypatch.setattr(backend, 'load_model', lambda *a, **kw: (model, {'checkpoint_sha256': 'a' * 64}))
    monkeypatch.setattr(erstream.runtime, 'configure_caches', lambda *args: None)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 2)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'set_device', lambda *args: None)
    ev = backend.create_evaluator('unused', atoms, devices=[0, 1], charge_sign=1.,
                                  dpa4c={'execution': 'reference', 'compress': False})
    try:
        from erstream.backends.dpa4c.lr_inference_executor import _DISPATCH_LOCK
        assert _DISPATCH_LOCK.locked()
        assert seen[0]['devices'] == ['cuda:0', 'cuda:1']
        ev(coord)
        receipt = ev.plan['execution_receipt']
        assert receipt['ranks'] == 2 and receipt['reference_calls'] == 1
        assert receipt['rank_receipts'][1]['device'] == 'cuda:1'
        assert not receipt['optimized'] and receipt['pme'] == 'root'
    finally:
        ev.close()
    assert ev.ev.closed and not _DISPATCH_LOCK.locked()


def test_spatial_runtime_charge_change_refused():
    """Rank workers keep the startup charge condition, so a runtime change must refuse, not go stale."""
    from types import SimpleNamespace
    cls = next(c for c in vars(backend).values() if isinstance(c, type) and 'set_total_charge' in vars(c))
    fake = SimpleNamespace(_closed=False, charge_spin=(0.0, 1.0), execution='reference',
                           settings={'multi_gpu': True}, evaluator=SimpleNamespace())
    with pytest.raises(ValueError, match='multi-GPU total_charge cannot change'):
        cls.set_total_charge(fake, 1.0)
    cls.set_total_charge(fake, 0.0)  # unchanged value is a no-op
