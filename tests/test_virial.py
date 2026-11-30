# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""FP64 virial contract and deformation regression gates (CPU by default)."""
import numpy as np
import pytest
import torch
from ase import Atoms

from erstream import build_evaluator
from test_model_pipeline import model_path  # noqa: F401


@pytest.fixture
def water():
    # Two water molecules; one crosses the periodic boundary in a triclinic box.
    return Atoms('OHHOHH', positions=[[.2, .3, .4], [23.5, .4, .3], [.4, 1.2, .5],
                                      [11.8, 12., 12.], [12.6, 12., 12.], [11.6, 12.8, 12.]],
                 cell=[[24., 0., 0.], [1., 24., 0.], [.5, .7, 24.]], pbc=True)


def make(path, atoms, **kw):
    return build_evaluator(path, atoms, **dict(dict(devices=['cpu'], precision='fp64', cueq=False,
                           tiles=2, mesh_spacing=0.75, spline_order=4, compute_virial=True), **kw))


@pytest.mark.parametrize('born', [False, True])
@pytest.mark.parametrize('single', [False, True])
def test_optional_tile_virial_work_cpu(model_path, monkeypatch, born, single):
    """Virial-off must not request edge cotangents or add Born graph-building VJPs."""
    from erstream.core import tiles
    from erstream.core.born import SYMMETRIC_U, assemble
    from erstream.models import load_model

    monkeypatch.setattr(tiles, 'PAD_NODES', 8)
    monkeypatch.setattr(tiles, 'PAD_EDGES', 16)
    engine, _ = load_model(model_path, precision='fp64', cueq=False, device='cpu')
    r = torch.tensor([[.2, .3, .4], [23.5, .4, .3], [1.2, .7, .6], [2.8, 1.1, .8]])
    ts = tiles.TileSet(engine, 4., 2, prune=True)
    ts.nt = torch.tensor([0, 1, 0, 0])
    ts.rebuild(r, torch.eye(3) * 24, .5, [torch.arange(4)], born)
    grad = torch.autograd.grad
    calls = []

    def record_grad(outputs, inputs, *args, **kwargs):
        targets = (inputs,) if isinstance(inputs, torch.Tensor) else tuple(inputs)
        calls.append((len(targets), kwargs.get('create_graph', False), kwargs.get('retain_graph', False)))
        return grad(outputs, inputs, *args, **kwargs)

    monkeypatch.setattr(torch.autograd, 'grad', record_grad)
    results = []
    # Also cover disabling virials after a virial-enabled call.
    for virial in (False, True, False):
        _, e, q = ts.pass1(r, born, single)
        calls.clear()
        idx, f, bp = ts.pass2(torch.tensor([.3, -.2, .4, -.5]), compute_virial=virial)
        assert calls[-1] == (2 if virial else 1, False, False)
        expected_born_calls = 4 + 1 + (6 if SYMMETRIC_U else 9)
        assert len(calls) == (expected_born_calls if born else 0) + 1
        assert sum(create for _, create, _ in calls) == int(born)
        assert (ts.virial is not None) == virial
        force = torch.zeros_like(r).index_add_(0, torch.cat(idx), torch.cat(f))
        result = [torch.cat(e), torch.cat(q), force]
        if born:
            result.append(assemble(len(r), torch.cat(q), *(torch.cat(x) for x in bp)))
        results.append(result)
    for result in results[1:]:
        for off, actual in zip(results[0], result):
            torch.testing.assert_close(actual, off, rtol=0, atol=1e-12)


def strain_check(ev, atoms):
    r, h = torch.tensor(atoms.positions, device=ev.home), atoms.cell.array.copy()
    ev(r)
    w = ev.virial.copy()
    delta = 2e-5
    for i in range(3):
        for j in range(i, 3):
            eps = np.zeros((3, 3)); eps[i, j] = delta
            eps = (eps + eps.T) / 2
            energies = []
            for sign in (1, -1):
                strain = np.eye(3) + sign * eps
                ev.set_cell(h @ strain)
                energies.append(ev(r @ torch.tensor(strain, device=ev.home)))
            fd = -(energies[0][0] - energies[1][0]) / (2 * delta)
            np.testing.assert_allclose(w[i, j], fd, rtol=1e-6, atol=1e-9)
    ev.set_cell(h)


def reference_check(ev, atoms, device='cpu'):
    from mace_er.nvalchemi.evaluator import DistributedEvaluator
    mesh = ev.ev.term.term.mesh_dimensions
    ref = DistributedEvaluator(ev.model, ev.atype, atoms.cell.array, devices=[device],
                               compute_virial=True, charge_sign=1., skin=0., total_charge=ev.total_charge,
                               long_range=dict(method='pme', mesh_dimensions=mesh, spline_order=4))
    assert tuple(ref.long_range_energy.mesh_dimensions) == tuple(mesh)
    try:
        r = torch.tensor(atoms.positions, device=ev.home)
        energy, force = ev(r)
        # build_evaluator installs lean PME globally. Use the stock upstream
        # reciprocal function here so this is an independent implementation.
        import mace_er.lr.term as term_module
        previous = term_module.pme_reciprocal_space
        try:
            term_module.pme_reciprocal_space = term_module._LEAN_PME_STOCK
            e, f = ref(r)
        finally:
            term_module.pme_reciprocal_space = previous
        np.testing.assert_allclose(ev.virial, ref.virial, rtol=0, atol=1e-9)
        np.testing.assert_allclose(energy, e, rtol=0, atol=1e-9)
        torch.testing.assert_close(force, f, rtol=0, atol=1e-9)
    finally:
        if hasattr(ref, 'close'):
            ref.close()


@pytest.mark.parametrize('born', [False, True])
def test_virial_cpu(model_path, water, monkeypatch, born):
    from erstream.core import tiles
    monkeypatch.setattr(tiles, 'PAD_NODES', 8)
    monkeypatch.setattr(tiles, 'PAD_EDGES', 16)
    # Upstream's native neighbor search is CUDA-only. Replace only that seam
    # with an independent ASE search, retaining its evaluator/strain/backward.
    from types import SimpleNamespace
    from ase.neighborlist import primitive_neighbor_list
    from mace_er.nvalchemi.nlist import STATUS_LEN

    class ASENeighborList:
        def __init__(self, n_node, rcut, device, *, cell, **kw):
            self.cell, self.rcut = cell.reshape(3, 3), rcut
            self.status = torch.zeros(STATUS_LEN, dtype=torch.int64)
            self.resizes = 0

        def search(self, nodes):
            i, j, shifts = primitive_neighbor_list('ijS', [True]*3, self.cell.numpy(),
                                                   nodes.detach().numpy(), self.rcut)
            self.i, self.j = torch.tensor(i), torch.tensor(j)
            self.shift = torch.tensor(shifts, dtype=torch.float64) @ self.cell

        def graph(self, leaf, strain, **kw):
            r = leaf.reshape(-1, 3)
            vec = r[self.j] - r[self.i] + self.shift
            if strain is not None:
                vec = vec @ strain
            return SimpleNamespace(edge_index=torch.stack([self.j, self.i]), edge_vec=vec)

    monkeypatch.setattr('mace_er.nvalchemi.driver.GpuNeighborList', ASENeighborList)
    outputs = []
    for k in (1, 2):
        ev = make(model_path, water, tiles=k, compute_born=born, warmup=False)
        try:
            reference_check(ev, water)
            outputs.append(ev.virial.copy())
            if k == 2:
                strain_check(ev, water)
                ev(torch.tensor(water.positions))
                before = ev.rebuilds
                ev(torch.tensor(water.positions))
                assert ev.rebuilds == before
                h = water.cell.array * 1.001
                ev.set_cell_device(torch.tensor(h))
                assert ev.virial is None
                ev(torch.tensor(water.positions * 1.001))
                assert ev.rebuilds == before
                assert torch.equal(ev.ev.tileset().cell, torch.tensor(h))
                np.testing.assert_allclose(ev.stress, -ev.virial / ev.volume)
                old = ev.cell.copy()
                with pytest.raises(ValueError, match='spacing drift'):
                    ev.set_cell(water.cell.array * 1.2)
                np.testing.assert_array_equal(old, ev.cell)
            ev.set_compute_virial(False)
            ev(torch.tensor(water.positions))
            assert ev.virial is None and ev.virial_dev is None and 'virial' not in ev.results
        finally:
            ev.close()
    np.testing.assert_allclose(*outputs, rtol=0, atol=1e-12)


@pytest.mark.parametrize('automatic', [False, True])
@pytest.mark.parametrize('mode,cell_mode', [('npt', 'isotropic'), ('npt', 'full'),
                                          ('nph', 'orthorhombic'), ('relax-cell', 'full'), ('nvt', 'full')])
def test_cell_cli(model_path, water, tmp_path, monkeypatch, mode, cell_mode, automatic):
    from erstream.cli import run, print_plan
    from types import SimpleNamespace
    from erstream.core import tiles
    monkeypatch.setattr(tiles, 'PAD_NODES', 8)
    monkeypatch.setattr(tiles, 'PAD_EDGES', 16)
    if automatic:
        monkeypatch.setattr(torch.cuda, 'get_device_properties',
                            lambda _: SimpleNamespace(name='B200', total_memory=80e9))
        monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda _: (80e9, 80e9))
        monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    if cell_mode == 'orthorhombic':
        water.set_cell([24]*3)
    cfg = dict(model=str(model_path), output=str(tmp_path / mode),
               evaluator=dict(devices=['cpu'], precision='fp64', cueq=False, tiles=0 if automatic else 2, planner='model',
                              mesh_spacing=0.75, spline_order=4),
               run=dict(mode=mode, steps=2, dt_fs=.001, log_every=1, checkpoint_every=1,
                        pressure_au=1e-5, pdamp_fs=1000, cell=cell_mode, thermostat='nhc'))
    cfg['_assigned_devices'] = ['cpu']
    if automatic:
        plan = print_plan(cfg, water)
        assert plan['compute_virial'] == (mode in ('npt', 'nph', 'relax-cell'))
    assert run(cfg, water.copy(), {}) in (0, 2)
    import json
    plan = json.loads((tmp_path / mode / 'plan.json').read_text())
    assert plan['assigned_devices'] == ['cpu']
    assert plan['compute_virial'] == (mode in ('npt', 'nph', 'relax-cell'))
    if mode in ('npt', 'nph'):
        import json
        rows = [json.loads(line) for line in (tmp_path / mode / 'thermo.jsonl').read_text().splitlines()]
        for row in rows:
            assert row['volume_A3'] > 0 and row['density_g_cm3'] > 0
            assert np.isfinite(row['pressure_bar'])
    if mode != 'relax-cell':
        cfg['run'].update(resume=True, steps=3)
        assert run(cfg, water.copy(), {}) == 0


@pytest.mark.gpu
def test_virial_gpu(gpu_inputs, gpu_head):
    path, atoms = gpu_inputs
    if not all(atoms.pbc):
        pytest.skip('periodic structure required')
    outputs = []
    for count, k in [(1, 1), (1, 2), (2, 2)]:
        if count > torch.cuda.device_count():
            continue
        ev = make(path, atoms, devices=count, tiles=k, cueq=True, mesh_spacing=0.75, head=gpu_head)
        try:
            reference_check(ev, atoms, 'cuda:0')
            outputs.append(ev.virial.copy())
            strain_check(ev, atoms)
        finally:
            ev.close()
    for w in outputs[1:]:
        np.testing.assert_allclose(w, outputs[0], rtol=0, atol=1e-9)
