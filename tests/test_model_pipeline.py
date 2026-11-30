# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Synthetic two-layer MACE-ER exercises the real pinned APIs on CPU."""
import numpy as np
import pytest
import torch
from ase import Atoms

from erstream import build_evaluator
from erstream.models import load_model


def small_model(num_interactions=2, alpha=0.6, heads=('Default',), **options):
    import mace_er
    from e3nn import o3
    from mace import modules
    from mace_er.model import MACEER
    del mace_er
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(3)
    return MACEER(
        r_max=4., num_bessel=4, num_polynomial_cutoff=5, max_ell=1,
        interaction_cls=modules.interaction_classes['RealAgnosticResidualInteractionBlock'],
        interaction_cls_first=modules.interaction_classes['RealAgnosticResidualInteractionBlock'],
        num_interactions=num_interactions, num_elements=2, hidden_irreps=o3.Irreps('4x0e + 4x1o'),
        MLP_irreps=o3.Irreps('4x0e' if len(heads) == 1 else f'{4*len(heads)}x0e'), atomic_energies=np.array([[0., -1.]]*len(heads)), avg_num_neighbors=3.,
        atomic_numbers=[1, 8], correlation=2, gate=modules.gate_dict['silu'], radial_MLP=[4, 4],
        radial_type='bessel', heads=list(heads), atomic_inter_scale=[1.]*len(heads), atomic_inter_shift=[0.]*len(heads),
        lr_arguments={'allow_unsafe_alpha': alpha < .6, 'reciprocal': {'alpha': alpha, 'method': 'pme', 'mesh_dimensions': [16]*3, 'spline_order': 4}},
        **options,
    ).double().eval()


@pytest.fixture
def model_path(tmp_path):
    path = tmp_path / 'tiny.model'
    torch.save(small_model(), path)
    return path


def test_fp64_cueq_constants_do_not_depend_on_load_order(tmp_path):
    """cuEquivariance caches its constants per process, so each load order runs in its own process."""
    import subprocess
    import sys
    pytest.importorskip('cuequivariance_torch')
    model_path = tmp_path / 'original-basis.model'
    torch.save(small_model(use_reduced_cg=False), model_path)  # this basis stores the projection
    code = """
import sys
import torch
from erstream.models import load_model
for precision in sys.argv[2:]:
    engine, _ = load_model(sys.argv[1], precision=precision, cueq=True, device='cpu', kernels={})
for product in engine.model.products:
    print('constants', product.symmetric_contractions.projection.double().flatten().tolist())
"""
    out = []
    for order in (['fp64'], ['mixed', 'fp64']):
        result = subprocess.run([sys.executable, '-c', code, str(model_path), *order], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr[-2000:]
        out.append([line for line in result.stdout.splitlines() if line.startswith('constants')])
    assert out[0] and out[0] == out[1]


@pytest.mark.parametrize('layers', [1, 2])
@pytest.mark.parametrize('precision', ['mixed', 'fp64'])
def test_multi_head_model_loads_with_default_kernels(tmp_path, layers, precision):
    path = tmp_path / 'two-head.model'
    torch.save(small_model(num_interactions=layers, heads=('bulk', 'clusters')), path)
    for head in ('bulk', 'clusters'):
        engine, meta = load_model(path, precision=precision, cueq=False, device='cpu', head=head)
        assert engine.head_name == meta['head'] == head
    with pytest.raises(ValueError, match='pass head='):
        load_model(path, precision=precision, cueq=False, device='cpu')


@pytest.mark.parametrize('periodic', [True, False])
def test_loaded_pipeline_cpu(model_path, periodic):
    from erstream.core.tiles import CellList
    from erstream.solvers.lr_global import long_range_global
    atoms = Atoms('HOHH', positions=[[11.6, 11.6, 12], [12.4, 12.4, 12], [11.5, 12.5, 12], [12.5, 11.5, 12]],
                  cell=[24]*3, pbc=periodic)
    ev = build_evaluator(model_path, atoms, devices=['cpu'], cueq=False, precision='fp64', tiles=2,
                         mesh_spacing=1.5, spline_order=4, solver_kwargs={'near_backend': 'cpu'})
    try:
        r = torch.tensor(atoms.positions, requires_grad=True)
        s, d, img = CellList(r.detach(), 4., torch.tensor(atoms.cell.array) if periodic else None).query(torch.arange(4))
        vec = r[s] - r[d]
        if periodic:
            vec = vec + img.to(r.dtype) @ torch.tensor(atoms.cell.array)
        whole = ev.model.forward_graph(ev.ev.node_type, torch.stack([s, d]), vec)
        lr = long_range_global(r, torch.tensor(atoms.cell.array), whole['charge_raw'], 'cpu', torch.float64,
                               term=ev.ev.term, charge_filter=ev.model.trained_charge_filter)
        loss = whole['energy'].sum() + (lr['dE_dq'] * whole['charge_raw']).sum()
        grad, = torch.autograd.grad(loss, r)
        energy, force = ev(r.detach())
        torch.testing.assert_close(torch.tensor(energy), whole['energy'].sum().detach() + lr['energy_long_range'], atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(force, -grad + lr['force_long_range'], atol=1e-10, rtol=1e-10)
        assert 'dE_dq' in ev.results and ev.model.receptive_hops == 2
        if not periodic:
            assert ev.plan['isolated_method'] == ev.results['isolated_method'] == 'exact'
        assert ev.ev.tileset().fwd.report()['state'] == 'engaged'
    finally:
        ev.close()


def test_mixed_loader_dtype(model_path):
    model = small_model()
    from erstream.compat.mixed_precision import configure
    configure(model)
    torch.save(model, model_path)
    eng, meta = load_model(model_path, precision='mixed', cueq=False, device='cpu')
    assert next(eng.model.node_embedding.parameters()).dtype == torch.float32
    assert next(eng.model.readouts.parameters()).dtype == torch.float64
    assert eng.trained_charge_filter is None
    assert meta['alpha_inverse_A'] == 0.6


@pytest.mark.parametrize('mode', ['nve', 'nvt'])
def test_cpu_cli_checkpoint_resume(model_path, tmp_path, mode):
    from erstream.cli import run
    atoms = Atoms('HOHH', positions=[[11.6, 11.6, 12], [12.4, 12.4, 12], [11.5, 12.5, 12], [12.5, 11.5, 12]],
                  cell=[24]*3, pbc=True)
    cfg = dict(model=str(model_path), output=str(tmp_path / 'run'),
               evaluator=dict(devices=['cpu'], cueq=False, precision='fp64', tiles=2, mesh_spacing=1.5, spline_order=4),
               run=dict(mode=mode, steps=2, dt_fs=0.01, log_every=1, checkpoint_every=1, frame_every=1))
    assert run(cfg, atoms.copy(), {}) == 0
    cfg['run'].update(resume=True, steps=3)
    assert run(cfg, atoms.copy(), {}) == 0
    from mace_er.nvalchemi.md import VelocityVerlet
    meta = VelocityVerlet.peek_checkpoint(tmp_path / 'run/state.ckpt.npz')
    assert meta['nsteps'] == 3
    import json
    rows = [json.loads(s) for s in (tmp_path / 'run/thermo.jsonl').read_text().splitlines()]
    assert [row['step'] for row in rows] == [0, 1, 2, 3]
    assert all('s_per_step' in row and 'rebuilds' in row for row in rows)

    cfg['output'] = str(tmp_path / 'continuous')
    cfg['run'].update(resume=False)
    assert run(cfg, atoms.copy(), {}) == 0
    with np.load(tmp_path / 'run/state.ckpt.npz') as resumed, np.load(tmp_path / 'continuous/state.ckpt.npz') as continuous:
        for key in ['positions', 'velocities']:
            np.testing.assert_allclose(resumed[key], continuous[key], atol=1e-12, rtol=0)


def test_cpu_minimize(model_path, tmp_path):
    from erstream.cli import run
    atoms = Atoms('HOHH', positions=[[11.6, 11.6, 12], [12.4, 12.4, 12], [11.5, 12.5, 12], [12.5, 11.5, 12]],
                  cell=[24]*3, pbc=True)
    cfg = dict(model=str(model_path), output=str(tmp_path / 'minimize'),
               evaluator=dict(devices=['cpu'], cueq=False, precision='fp64', tiles=2, mesh_spacing=1.5, spline_order=4),
               run=dict(mode='minimize', steps=1, fmax=1e-15))
    assert run(cfg, atoms, {}) in (0, 2)
    assert (tmp_path / 'minimize/minimized.extxyz').is_file()


@pytest.mark.parametrize('periodic', [True, False])
def test_born_profile_pipeline_cpu(model_path, periodic, monkeypatch):
    atoms = Atoms('HOHH', positions=[[11.6, 11.6, 12], [12.4, 12.4, 12], [11.5, 12.5, 12], [12.5, 11.5, 12]],
                  cell=[24]*3, pbc=periodic)
    outputs = []
    for enabled in ['0', '1']:
        monkeypatch.setenv('ERS_PROFILE', enabled)
        ev = build_evaluator(model_path, atoms, devices=['cpu'], cueq=False, precision='fp64', tiles=2,
                             compute_born=True, mesh_spacing=1.5, spline_order=4,
                             solver_kwargs={'near_backend': 'cpu'})
        try:
            r = torch.tensor(atoms.positions)
            for _ in range(2):
                energy, force = ev(r)
            assert ev.rebuilds == 1
            outputs.append((energy, force.clone(), ev.ev.results['born'].clone()))
            if enabled == '1':
                phases = ev.last['rank_phases'][0]
                assert phases['born_pair'] > 0 and phases['stage_long_range'] > 0
                assert 'topology' not in phases  # reset; second call reuses topology
            else:
                assert 'rank_phases' not in ev.last
        finally:
            ev.close()
    assert outputs[0][0] == outputs[1][0]
    assert all(torch.equal(a, b) for a, b in zip(outputs[0][1:], outputs[1][1:]))


@pytest.mark.parametrize('periodic', [True, False])
@pytest.mark.parametrize('single', [True, False])
@pytest.mark.parametrize('prune', [True, False])
def test_born_padding_cpu(model_path, periodic, single, prune, monkeypatch):
    from erstream.core import tiles
    from erstream.core.born import assemble
    monkeypatch.setattr(tiles, 'PAD_NODES', 8)
    monkeypatch.setattr(tiles, 'PAD_EDGES', 16)
    eng, _ = load_model(model_path, precision='fp64', cueq=False, device='cpu')
    # Cross a periodic boundary, with multiple owners and halo depths.
    r = torch.tensor([[0.2, 0.3, 0.4], [23.5, 0.4, 0.3], [1.2, 0.7, 0.6], [2.8, 1.1, 0.8]])
    cell = torch.eye(3) * 24 if periodic else None
    nt = torch.tensor([0, 1, 0, 0])
    owners = [torch.tensor([0, 1]), torch.tensor([2, 3])]
    outputs, ownership, topology = [], [], []
    padded_shapes = []
    original_pad = tiles.pad_graph

    def record_pad(*args,**kwargs):
        result = original_pad(*args,**kwargs)
        padded_nt, s, d, vec, depth = result
        assert all(n % 8 == 0 for n in depth)
        assert len(padded_nt) == sum(depth)
        assert s.shape == d.shape == vec.shape[:1]
        bounds = torch.tensor([0] + list(np.cumsum(depth)))
        edge_bounds = torch.searchsorted(d, bounds)
        assert all(int(n) % 16 == 0 for n in torch.diff(edge_bounds)[:-1])
        padded_shapes.append((len(padded_nt), len(s), tuple(depth)))
        return result

    monkeypatch.setattr(tiles, 'pad_graph', record_pad)
    for padded in [False, True]:
        ts = tiles.TileSet(eng, 4., 2, prune=prune)
        ts.buckets = padded
        ts.nt = nt
        ts.rebuild(r, cell, 0.5, owners, True)
        own, energy, charge = ts.pass1(r, True, single)
        idx, forces, bp = ts.pass2(torch.tensor([0.3, -0.2, 0.4, -0.5]), compute_virial=periodic)
        assert all(torch.equal(actual, expected) for actual, expected in zip(own, owners))
        assert [e.shape for e in energy] == [q.shape for q in charge] == [o.shape for o in owners]
        assert all(f.shape == (len(i), 3) for i, f in zip(idx, forces))
        assert bool(padded_shapes) == padded
        ownership.append([x.clone() for group in (own, idx, bp[0], bp[2]) for x in group])
        topology.append([(t.A.clone(), None if t.I is None else t.I.clone(), t.s.clone(), t.d.clone(),
                          None if t.img is None else t.img.clone(), tuple(t.depth)) for t in ts.tiles])
        f = torch.zeros_like(r).index_add_(0, torch.cat(idx), torch.cat(forces))
        q = torch.zeros(len(r)).index_copy_(0, torch.cat(own), torch.cat(charge))
        z = assemble(len(r), q, *(torch.cat(x) for x in bp))
        # Each energy row is an individual owner's energy (eV/atom).
        outputs.append([torch.cat(energy), q, f, z] + ([ts.virial.clone()] if periodic else []))
    assert len(ownership[0]) == len(ownership[1])
    assert all(torch.equal(a, b) for a, b in zip(*ownership))
    for unpadded_tile, padded_tile in zip(*topology):
        for a, b in zip(unpadded_tile, padded_tile):
            if isinstance(a, torch.Tensor):
                assert torch.equal(a, b)
            else:
                assert a == b
    for unpadded, padded in zip(*outputs):
        assert unpadded.shape == padded.shape
        torch.testing.assert_close(unpadded, padded, atol=1e-12, rtol=0)


@pytest.mark.parametrize('periodic', [True, False])
def test_build_born_warmup_cpu(model_path, periodic, monkeypatch):
    from erstream.core import tiles
    monkeypatch.setattr(tiles, 'PAD_NODES', 8)
    monkeypatch.setattr(tiles, 'PAD_EDGES', 16)
    atoms = Atoms('HOHH', positions=[[11.6, 11.6, 12], [12.4, 12.4, 12], [11.5, 12.5, 12], [12.5, 11.5, 12]],
                  cell=[24]*3, pbc=periodic)
    outputs = []
    for warmup in [False, True]:
        ev = build_evaluator(model_path, atoms, devices=['cpu'], cueq=False, precision='fp64', tiles=1,
                             compute_born=True, warmup=warmup, mesh_spacing=1.5, spline_order=4,
                             solver_kwargs={'near_backend': 'cpu'})
        try:
            assert ev.calls == 0 and not ev.results
            assert (ev.plan['warmup_seconds'] > 0) == warmup
            assert ev.plan['owned_atoms_per_rank'] == [4]
            assert ev.plan['owned_atom_imbalance']['max_over_mean'] == 1
            assert 'Low rank balance freedom' in ev.plan['warnings'][0]
            energy, force = ev(torch.tensor(atoms.positions))
            assert ev.rebuilds == 1
            outputs.append((energy, force.clone(), ev.ev.results['born'].clone()))
        finally:
            ev.close()
    assert outputs[0][0] == outputs[1][0]
    assert all(torch.equal(a, b) for a, b in zip(outputs[0][1:], outputs[1][1:]))


@pytest.mark.parametrize('periodic', [False, True])
def test_auto_planner_cpu_pipeline(model_path, monkeypatch, periodic):
    """Real CPU evaluator construction and execution with mocked GPU capacity only."""
    from types import SimpleNamespace
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(name='B200', total_memory=80e9))
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda _: (80e9, 80e9))
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    atoms = Atoms('HOHH', positions=[[11.6, 11.6, 12], [12.4, 12.4, 12], [11.5, 12.5, 12], [12.5, 11.5, 12]],
                  cell=[24]*3, pbc=periodic)
    opts = dict(devices=['cpu'], precision='fp64', cueq=False, solver_kwargs={'near_backend': 'cpu'}, warmup=False,
                compute_virial=periodic, mesh_spacing=1.5)
    auto = build_evaluator(model_path, atoms, planner='model', **opts)
    manual = build_evaluator(model_path, atoms, tiles=auto.plan['choice']['grid'], **opts)
    try:
        assert auto.plan['choice']['devices'] == 1
        assert auto.plan['probe_timings'] == []
        r = torch.tensor(atoms.positions)
        e, f = auto(r)
        e_ref, f_ref = manual(r)
        if periodic:
            assert auto.plan['compute_virial']
            assert auto.plan['choice']['virial_bytes'] > 0
            np.testing.assert_allclose(auto.virial, manual.virial, rtol=0, atol=0)
        assert e == e_ref
        torch.testing.assert_close(f, f_ref, rtol=0, atol=0)
    finally:
        auto.close()
        manual.close()


@pytest.mark.parametrize('periodic,compute_virial', [(False, False), (True, False), (True, True)])
def test_auto_cache_roundtrip_cpu(model_path, monkeypatch, tmp_path, periodic, compute_virial):
    """Both backends persist and consume the same cache, without executing CUDA."""
    from types import SimpleNamespace
    import erstream.plan.resource as resource
    monkeypatch.setenv('ERS_CACHE_DIR', str(tmp_path / 'cache'))
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(name='B200', total_memory=80e9))
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda _: (80e9, 80e9))
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', lambda _: None)
    monkeypatch.setattr(torch.cuda, 'max_memory_reserved', lambda _: 0)
    measurements = []
    def timing(ev, atoms, warmups, calls):
        assert ev.compute_virial == compute_virial
        ev(torch.tensor(atoms.positions))
        assert (ev.virial is not None) == compute_virial
        measurements.append((warmups, calls))
        return [.01] * calls
    monkeypatch.setattr(resource, 'timed_calls', timing)
    atoms = Atoms('HOHH', positions=[[11.6, 11.6, 12], [12.4, 12.4, 12], [11.5, 12.5, 12], [12.5, 11.5, 12]],
                  cell=[24]*3, pbc=periodic)
    opts = dict(devices=['cpu'], precision='fp64', cueq=False, warmup=False, mesh_spacing=1.5,
                solver_kwargs={'near_backend': 'cpu'})
    opts['compute_virial'] = compute_virial
    first = build_evaluator(model_path, atoms, **opts)
    choice = first.plan['choice']
    key = first.plan['cache_key']
    assert not first.plan['cache_hit']
    first.close()
    assert resource.cache_path(key).is_file()
    measurements.clear()
    again = build_evaluator(model_path, atoms, **opts)
    try:
        assert again.plan['cache_key'] == key
        assert again.plan['cache_hit']
        assert again.plan['choice'] == choice
        assert measurements == [(2, 3)]
        if compute_virial:
            compute_virial = False
            force_only = build_evaluator(model_path, atoms, **dict(opts, compute_virial=False))
            try:
                assert force_only.plan['cache_key'] != key
                assert not force_only.plan['cache_hit']
            finally:
                force_only.close()
    finally:
        again.close()


def test_open_stage_preserves_momenta(model_path, tmp_path):
    """A stage boundary without thermalization equals continuous Verlet MD."""
    from erstream.cli import run
    atoms = Atoms('HOHH', positions=[[0, 0, 0], [.9, .2, 0], [0, 1, 0], [1, 1, .5]])
    cfg = dict(model=str(model_path), output=str(tmp_path / 'part'),
               evaluator=dict(devices=['cpu'], cueq=False, precision='fp64', tiles=2),
               run=dict(mode='nve', steps=2, dt_fs=.001, log_every=1, checkpoint_every=2))
    part, whole = atoms.copy(), atoms.copy()
    assert run(cfg, part, {}) == 0
    cfg['run']['initialize_velocities'] = False
    assert run(cfg, part, {}) == 0
    cfg['output'] = str(tmp_path / 'whole')
    cfg['run'].update(steps=4, initialize_velocities=True)
    assert run(cfg, whole, {}) == 0
    np.testing.assert_allclose(part.positions, whole.positions, atol=1e-12, rtol=0)
    np.testing.assert_allclose(part.get_momenta(), whole.get_momenta(), atol=1e-12, rtol=0)
