# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Slab and ASE numerical gates using a synthetic, untrained two-layer model."""
import numpy as np
import pytest
import torch
from ase import Atoms, units
from ase.build import molecule
from ase.calculators.calculator import PropertyNotImplementedError
from ase.md.verlet import VelocityVerlet
from ase.optimize import BFGS, FIRE

from erstream import build_evaluator
from erstream.ase import ERStreamCalculator
from erstream.core.slab import prepare_slab
from test_model_pipeline import model_path  # noqa: F401


@pytest.fixture(autouse=True)
def small_buckets(monkeypatch):
    from erstream.core import tiles
    monkeypatch.setattr(tiles, 'PAD_NODES', 0)
    monkeypatch.setattr(tiles, 'PAD_EDGES', 16)


def water_slab(n=10):
    water = molecule('H2O')
    # Deterministic geometry fixture, not an equilibrated/physical MD seed.
    atoms = Atoms(cell=[40, 40, 100], pbc=[True, True, False])
    for x in range(n):
        for y in range(n):
            w = water.copy()
            w.positions += [5 + 3.4*x, 5 + 3.4*y, 48 + .15*((x+y) % 3)]
            atoms += w
    return atoms


def options(**kw):
    return dict(dict(devices=['cpu'], precision='fp64', cueq=False, tiles=1,
                     mesh_spacing=1.5, spline_order=4, warmup=False,
                     response='recompute', bucket_policy='legacy'), **kw)


def whole_reference(ev, atoms, born=True):
    """ASE graph + stock PME, with an image-aware full charge-Jacobian oracle.

    The minimum-image contraction is valid only when the entire charge
    receptive radius fits within half of every periodic cell height. Refuse
    larger supports: a quotient Jacobian cannot separate multiple images of
    the same atom. Such cells need an independently unrolled supercell oracle.
    """
    from ase.neighborlist import primitive_neighbor_list
    from mace_er.lr.system import SystemLongRangeEnergy
    import mace_er.lr.term as tm
    r = torch.tensor(atoms.positions, dtype=torch.float64, device=ev.home, requires_grad=True)
    h = torch.tensor(atoms.cell.array, dtype=torch.float64, device=ev.home)
    i, j, shifts = primitive_neighbor_list('ijS', atoms.pbc, atoms.cell.array, atoms.positions, ev.model.get_rcut())
    i, j = [torch.tensor(a, device=ev.home) for a in (i, j)]
    shifts = torch.tensor(shifts, dtype=torch.float64, device=ev.home)
    whole = ev.model.forward_graph(torch.tensor(ev.atype, device=ev.home), torch.stack([j, i]), r[j]-r[i]+shifts@h)
    raw = whole['charge_raw'].double()
    q = raw + (ev.total_charge - raw.sum()) / len(raw)
    assert ev.model.trained_charge_filter is None
    term = SystemLongRangeEnergy(alpha=ev.model.model.lr_settings.alpha, method='pme', mesh_dimensions=ev.plan['mesh_dimensions'],
                                 spline_order=4, slab_correction=True, pbc=tuple(atoms.pbc))
    old = tm.pme_reciprocal_space
    tm.pme_reciprocal_space = tm._LEAN_PME_STOCK
    try:
        lr = term(r.reshape(1, -1, 3), q.reshape(1, -1), h.reshape(1, 3, 3)).sum()
        dq, = torch.autograd.grad(lr, raw, retain_graph=True)
        energy = whole['energy'].sum() + lr
        grad, = torch.autograd.grad(energy, r, retain_graph=born)
    finally:
        tm.pme_reciprocal_space = old
    z = None
    if born:
        radius = ev.model.get_rcut() * ev.model.receptive_hops
        heights = 1 / torch.linalg.vector_norm(torch.linalg.inv(h), dim=0)
        periodic = torch.tensor(atoms.pbc, dtype=torch.bool, device=ev.home)
        if bool((2 * radius >= heights[periodic]).any()):
            raise ValueError('minimum-image Born reference requires charge receptive radius below half each periodic cell height')
        jac = torch.stack([torch.autograd.grad(raw[k], r, retain_graph=True)[0] for k in range(len(raw))])
        # jac[j,i,b] = dq_j/dr_ib. Under the support bound above, every
        # contributing pair has a unique image, even for a triclinic cell.
        # The open axis remains unwrapped.
        delta = r.detach()[None, :, :] - r.detach()[:, None, :]
        image = torch.round(delta @ torch.linalg.inv(h))
        image[:, :, ~periodic] = 0
        delta -= image @ h
        t = torch.einsum('ija,jib->iab', delta, jac)
        u = torch.einsum('ija,ijb->iab', delta, jac)
        z = q.detach()[:, None, None] * torch.eye(3, device=ev.home) + (t+u)/2
    # Match the evaluator's reporting convention after the raw energy/force
    # contractions, leaving the independent stock physics oracle untouched.
    sign = ev.charge_sign
    assert sign in (-1., 1.)
    return [energy.detach(), -grad.detach(), sign*q.detach(), sign*dq.detach(),
            None if z is None else sign*z]


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda:0', marks=pytest.mark.gpu)])
@pytest.mark.parametrize('precision', ['fp64', 'mixed'])
@pytest.mark.parametrize('charge', [0., 1.25])
def test_slab_reference(model_path, precision, charge, device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('requires a CUDA GPU')
    atoms = water_slab()
    atoms.info['total_charge'] = charge
    results = []
    for grid in [1, (2, 2, 3)]:
        ev = build_evaluator(model_path, atoms, **options(devices=[device], tiles=grid, precision=precision, compute_born=True))
        try:
            e, f = ev(torch.tensor(atoms.positions))
            got = [torch.tensor(e, device=ev.home), f.clone()] + [ev.ev.results[k].clone() for k in ['charge', 'dE_dq', 'born']]
            if precision == 'fp64' and grid == 1:
                ref = whole_reference(ev, atoms)
            results.append(got)
        finally:
            ev.close()
    labels = ['E', 'F', 'q', 'adjoint', 'Zpair']
    comparisons = [('tiles', results[0], results[1])]
    if precision == 'fp64':
        comparisons.append(('stock-reference', results[0], ref))
    for name, got, want in comparisons:
        errors = {k: float((a-b).abs().max()) for k, a, b in zip(labels, got, want)}
        print(f'\nslab {precision} Q={charge} {name}: {errors}')
        for a, b in zip(got, want):
            torch.testing.assert_close(a, b, atol=1e-8 if precision == 'fp64' else 1e-5,
                                       rtol=1e-8 if precision == 'fp64' else 1e-4)


@pytest.mark.parametrize('axis', [0, 1, 2])
def test_slab_geometry_and_crossing(model_path, axis):
    a = water_slab(2)
    perm = np.roll(np.arange(3), axis-2)
    a.positions = a.positions[:, perm]
    a.cell = np.diag(np.array([40, 40, 100])[perm])
    a.pbc = np.array([True, True, False])[perm]
    axis = list(a.pbc).index(False)
    r, h = prepare_slab(a.positions, a.cell.array, tuple(a.pbc), open_axis_length=120)
    assert h[axis, axis] == 120
    shifted = r.clone(); shifted[0, axis] += 120
    unwrapped, _ = prepare_slab(shifted, h, tuple(a.pbc))
    torch.testing.assert_close(unwrapped-r, (unwrapped-r)[0].expand_as(r))
    ev = build_evaluator(model_path, a, **options(tiles=(2, 2, 3), solver_kwargs={'slab_open_axis_length': 120}))
    try:
        order, counts = ev.ev._tile_order(r, h)
        assert sorted(order.tolist()) == list(range(len(a))) and sum(counts) == len(a)
        e, f = ev(r); f = f.clone()
        other, force = ev(shifted)
        assert abs(e-other) < 1e-10
        torch.testing.assert_close(force, f, atol=1e-10, rtol=1e-10)
    finally:
        ev.close()


def test_refusals(model_path):
    atoms = water_slab(2)
    atoms.pbc = [True, False, False]
    with pytest.raises(ValueError, match='two open axes'):
        build_evaluator(model_path, atoms, **options())
    atoms.pbc = [True, True, False]
    with pytest.raises(ValueError, match='virial requires'):
        build_evaluator(model_path, atoms, **options(compute_virial=True))
    bad = torch.tensor([[0., 0., z] for z in range(0, 100, 10)], dtype=torch.float64)
    with pytest.raises(ValueError, match='less than half'):
        prepare_slab(bad, atoms.cell.array, tuple(atoms.pbc))
    with pytest.raises(ValueError, match='vacuum gap'):
        prepare_slab(atoms.positions, atoms.cell.array, tuple(atoms.pbc), cutoff=100)


@pytest.mark.parametrize('boundary', ['slab', 'open', 'periodic'])
def test_ase_native_reuse(model_path, boundary):
    atoms = water_slab(2)
    atoms.pbc = {'slab': [True, True, False], 'open': False, 'periodic': True}[boundary]
    opts = options(compute_born=True)
    calc = ERStreamCalculator(model_path, **opts)
    atoms.calc = calc
    native = build_evaluator(model_path, atoms, **opts)
    try:
        energy, force = native(torch.tensor(atoms.positions))
        assert atoms.get_potential_energy() == energy
        np.testing.assert_array_equal(atoms.get_forces(), force.numpy())
        np.testing.assert_array_equal(atoms.get_charges(), native.results['charge'])
        np.testing.assert_array_equal(calc.get_property('born', atoms), np.asarray(native.results['born']).reshape(-1, 9))
        first = calc.evaluator
        atoms.positions += .001
        atoms.get_forces()
        assert calc.evaluator is first and first.rebuilds == 1
        assert first.charge_sign == -1.
        for charge, sign in [(1., 1.), (0., -1.)]:
            atoms.info['charge'] = charge
            assert abs(atoms.get_charges().sum()-charge) < 1e-12
            assert calc.evaluator is first
            assert first.charge_sign == first.plan['charge_sign'] == sign
        atoms.numbers[0] = 1
        atoms.get_forces()
        assert calc.evaluator is not first
        second = calc.evaluator
        del atoms[-3:]
        atoms.get_forces()
        assert calc.evaluator is not second
        if boundary != 'periodic':
            with pytest.raises(PropertyNotImplementedError, match='stress requires'):
                atoms.get_stress()
        else:
            third = calc.evaluator
            atoms.pbc = False
            atoms.get_forces()
            assert calc.evaluator is not third
    finally:
        native.close(); calc.close()
    assert calc.evaluator is None


@pytest.mark.parametrize('optimizer', [BFGS, FIRE])
def test_ase_md_and_relaxation(model_path, optimizer):
    atoms = molecule('H2O')
    calc = ERStreamCalculator(model_path, **options())
    atoms.calc = calc
    try:
        atoms.set_velocities(np.zeros((len(atoms), 3)))
        VelocityVerlet(atoms, timestep=.001*units.fs).run(3)
        optimizer(atoms, logfile=None).run(fmax=1e-15, steps=3)
        assert np.isfinite(atoms.positions).all() and np.isfinite(atoms.get_forces()).all()
        assert calc.evaluator.calls >= 4
    finally:
        calc.close()


def test_ase_stress_fd_and_cell(model_path):
    a = water_slab(2); a.pbc = True
    calc = ERStreamCalculator(model_path, **options())
    a.calc = calc
    try:
        a.get_forces()
        first = calc.evaluator
        assert first.plan['compute_virial']
        stress = a.get_stress(voigt=False)
        assert calc.evaluator is first
        h, r, volume = a.cell.array.copy(), a.positions.copy(), a.get_volume()
        delta = 2e-5
        errors = []
        for i in range(3):
            for j in range(i, 3):
                eps = np.zeros((3, 3)); eps[i,j] = delta; eps = (eps+eps.T)/2
                energies = []
                for sign in [1, -1]:
                    strain = np.eye(3) + sign*eps
                    a.set_cell(h@strain); a.positions = r@strain
                    energies.append(a.get_potential_energy())
                fd = (energies[0]-energies[1])/(2*delta*volume)
                errors.append(abs(stress[i,j]-fd))
                np.testing.assert_allclose(stress[i,j], fd, atol=1e-10, rtol=1e-5)
        print('\nASE stress FD max eV/A^3:', max(errors))
        assert calc.evaluator is first
        a.set_cell(h*1.5)
        with pytest.raises(ValueError, match='mesh spacing drift'):
            a.get_forces()
    finally:
        calc.close()


@pytest.mark.gpu
@pytest.mark.multi_gpu
@pytest.mark.parametrize('precision', ['fp64', 'mixed'])
def test_slab_multigpu(model_path, precision):
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip('requires two CUDA GPUs')
    a = water_slab()
    outputs = []
    for devices in [1, 2]:
        ev = build_evaluator(model_path, a, **options(devices=devices, precision=precision, tiles=(2,2,3), compute_born=True))
        try:
            e, f = ev(torch.tensor(a.positions, device=ev.home))
            outputs.append([torch.tensor(e), f.cpu().clone()] + [ev.ev.results[k].cpu().clone() for k in ['charge', 'dE_dq', 'born']])
        finally:
            ev.close()
    for x,y in zip(*outputs):
        torch.testing.assert_close(x,y,atol=1e-8 if precision == 'fp64' else 1e-5,rtol=1e-8 if precision == 'fp64' else 1e-4)


def test_slab_planner_padding(model_path, monkeypatch):
    from types import SimpleNamespace
    from erstream.plan import memory
    from erstream.plan.resource import prepare_statistics
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(name='B200', total_memory=80e9))
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda _: (80e9, 80e9))
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    a = water_slab(2)
    ev = build_evaluator(model_path, a, **options(tiles=0, planner='model', memory_probe=False,
                         memory_model=memory.fallback('fp64'), solver_kwargs={'slab_open_axis_length': 160}))
    try:
        assert ev.plan['mesh_dimensions'][2] >= np.ceil(160/1.5)
        assert ev.cell[2, 2] == 160
        frac, lengths, _ = prepare_statistics(a.positions, ev.cell, slab_axis=2)
        assert np.isclose(np.ptp(frac[:, 2]), 1)
        assert lengths[2] < 2
        e, f = ev(torch.tensor(a.positions))
        assert np.isfinite(e) and bool(torch.isfinite(f).all())
    finally:
        ev.close()


def test_slab_triclinic_force_fd(model_path):
    a = water_slab(2)
    a.cell = [[40, 0, 0], [2, 40, 0], [3, 4, 100]]
    # Rotate the slab normal away from a Cartesian coordinate axis.
    angle = .3
    rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
    a.cell = a.cell.array @ rotation
    a.positions = a.positions @ rotation
    a.info['total_charge'] = 1.25
    ev = build_evaluator(model_path, a, **options(tiles=(2,2,3), mesh_spacing=.75))
    try:
        r = torch.tensor(a.positions)
        e, f = ev(r); f = f.clone()
        ref = whole_reference(ev, a, born=False)
        torch.testing.assert_close(f, ref[1], atol=1e-8, rtol=1e-8)
        assert abs(e-float(ref[0])) < 1e-8
        print('triclinic stock-reference force max:', float((f-ref[1]).abs().max()))
        errors, stock_errors = [], []
        for axis in range(3):
            delta = torch.zeros_like(r); delta[0, axis] = 1e-5
            fd = -(ev(r+delta)[0]-ev(r-delta)[0])/(2e-5)
            errors.append(abs(fd-f[0,axis].item()))
            stock_energies = []
            for sign in [1, -1]:
                displaced = a.copy(); displaced.positions = (r+sign*delta).numpy()
                stock_energies.append(float(whole_reference(ev, displaced, born=False)[0]))
            stock_fd = -(stock_energies[0]-stock_energies[1])/(2e-5)
            stock_errors.append(abs(stock_fd-float(ref[1][0,axis])))
            # Keep stock E/F parity strict; separately bound the residual
            # of the energy finite difference shared by the stock solve.
            assert abs(stock_fd-fd) < 1e-8
            assert errors[-1] < 1e-6
        print('\ntriclinic charged slab force FD max eV/A:', max(errors), 'stock:', max(stock_errors))
    finally:
        ev.close()


def test_slab_correction_adjoint_fd():
    from erstream.core.slab import SlabTerm, moments
    from mace_er.lr.reference.ewald_torch import slab_correction_per_atom
    from mace_er.lr.term import COULOMB_CONSTANT_EV_A

    class ZeroTerm(torch.nn.Module):
        def forward(self, r, q, h):
            return q * 0

    r = torch.tensor([[1., 2., 3.], [2., 3., 4.], [3., 2., 5.]], dtype=torch.float64, requires_grad=True)
    q = torch.tensor([.4, -.2, -.2], dtype=torch.float64, requires_grad=True)
    h = torch.diag(torch.tensor([20., 20., 60.], dtype=torch.float64))
    term = SlabTerm(ZeroTerm(), 2)
    for net in [0., 1.25]:
        projected = q + (net-q.sum())/len(q)
        energy = term(r, projected, h).sum()
        ref = slab_correction_per_atom(r, projected, h, 2).sum()*COULOMB_CONSTANT_EV_A
        torch.testing.assert_close(energy, ref, atol=1e-14, rtol=1e-14)
        gq, gr = torch.autograd.grad(energy, [q, r])
        for i in range(3):
            delta = torch.zeros_like(q); delta[i] = 1e-5
            es = []
            for sign in [1, -1]:
                qp = q+sign*delta; qp = qp+(net-qp.sum())/len(qp)
                es.append(term(r, qp, h).sum())
            fd = (es[0]-es[1])/(2e-5)
            torch.testing.assert_close(gq[i], fd, atol=1e-10, rtol=1e-9)
        # Disjoint owner reductions must equal full-system moments, including
        # an empty rank. The surrogate must preserve both position/q adjoints.
        term.global_moments = sum(moments(r, projected, h, 2, idx).detach()
                                  for idx in [torch.tensor([0]), torch.tensor([], dtype=torch.long), torch.tensor([1,2])])
        projected = q + (net-q.sum())/len(q)
        reduced = term(r, projected, h).sum()
        rq, rr = torch.autograd.grad(reduced, [q, r])
        torch.testing.assert_close(reduced, energy, atol=1e-14, rtol=1e-14)
        torch.testing.assert_close(rq, gq, atol=1e-14, rtol=1e-14)
        torch.testing.assert_close(rr, gr, atol=1e-14, rtol=1e-14)
        term.global_moments = None


def boundary_liquid_slab(atoms):
    """Keep the input's liquid density, open z with vacuum, wrap only x/y."""
    a = atoms.copy()
    a.wrap()
    cell = a.cell.array.copy()
    normal = np.cross(cell[0], cell[1]); normal /= np.linalg.norm(normal)
    cell[2] += 40 * normal
    a.cell = cell
    a.pbc = [True, True, False]
    a.positions += 20 * normal + (cell[0]+cell[1])/2
    a.wrap()
    a.info['total_charge'] = 0.
    a.info.pop('charge', None)
    return a


@pytest.mark.parametrize('kind', ['synthetic', 'liquid-density'])
@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda:0', marks=pytest.mark.gpu)])
def test_slab_boundary_pair_reference(model_path, kind, device):
    from pathlib import Path
    from ase.io import read
    from ase.neighborlist import primitive_neighbor_list
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('requires a CUDA GPU')
    if kind == 'synthetic':
        a = water_slab()
        a.positions += (a.cell[0]+a.cell[1])/2
        a.wrap()
    else:
        seed = read(Path(__file__).parent/'fixtures/liquid_256.extxyz')
        assert .7 < seed.get_masses().sum()/seed.get_volume()*1.66053906660 < .8
        a = boundary_liquid_slab(seed)
    ev = build_evaluator(model_path, a, **options(devices=[device], tiles=(2,2,1), compute_born=True))
    try:
        _, _, shifts = primitive_neighbor_list('ijS', a.pbc, a.cell.array, a.positions, ev.model.get_rcut())
        assert np.any(shifts[:, :2] != 0), 'fixture must have boundary-crossing edges'
        e, f = ev(torch.tensor(a.positions))
        got = [torch.tensor(e, device=ev.home), f.clone()] + [ev.ev.results[k].clone() for k in ['charge','dE_dq','born']]
        ref = whole_reference(ev, a)
        errors = {k: float((x-y).abs().max()) for k,x,y in zip(['E','F','q','adjoint','Zpair'],got,ref)}
        print(f'\nboundary slab {kind} {device}, N={len(a)}: {errors}')
        for x,y in zip(got,ref):
            torch.testing.assert_close(x,y,atol=1e-8,rtol=1e-8)
        # Demonstrate invariance to the choice of periodic coordinate branch.
        shifted = a.copy(); shifted.positions += (a.cell[0]+a.cell[1])/2; shifted.wrap()
        ev(torch.tensor(shifted.positions))
        torch.testing.assert_close(ev.ev.results['born'],got[-1],atol=1e-8,rtol=1e-8)
    finally:
        ev.close()


@pytest.mark.gpu
def test_trained_slab_reference(gpu_inputs, gpu_head):
    from erstream.models import load_model
    path, seed = gpu_inputs
    if not all(seed.pbc) or abs(np.linalg.det(seed.cell.array)) < 1e-12:
        pytest.skip('trained slab reference requires a periodic input water box')
    head = gpu_head
    # Expand in-plane until the independent minimum-image oracle is valid.
    eng, _ = load_model(path, precision='fp64', cueq=False, device='cpu', head=head)
    radius = eng.get_rcut()*eng.receptive_hops
    heights = 1/np.linalg.norm(np.linalg.inv(seed.cell.array),axis=0)
    repeats = tuple(max(1, int(np.floor(2*radius/heights[i]))+1) if i<2 else 1 for i in range(3))
    a = boundary_liquid_slab(seed.repeat(repeats))
    del eng
    reference = None
    for cueq, tiles in [(False,1),(True,(2,2,1))]:
        ev = build_evaluator(path,a,**options(devices=[0],head=head,cueq=cueq,tiles=tiles,compute_born=True,mesh_spacing=1.0))
        try:
            e,f = ev(torch.tensor(a.positions))
            got = [torch.tensor(e,device=ev.home),f.clone()] + [ev.ev.results[k].clone() for k in ['charge','dE_dq','born']]
            if reference is None:
                reference = whole_reference(ev,a)
            errors = {k:float((x-y).abs().max()) for k,x,y in zip(['E','F','q','adjoint','Zpair'],got,reference)}
            print(f'\ntrained slab head={head}, cueq={cueq}, tiles={tiles}, N={len(a)}: {errors}')
            for x,y in zip(got,reference):
                torch.testing.assert_close(x,y,atol=1e-8,rtol=1e-8)
        finally:
            ev.close()


def test_pair_reference_refuses_multiple_image_support(model_path):
    a = water_slab(2)
    a.cell[0, 0] = 15.  # model charge radius 8 A exceeds half this period
    ev = build_evaluator(model_path,a,**options())
    try:
        ev(torch.tensor(a.positions))
        with pytest.raises(ValueError,match='charge receptive radius'):
            whole_reference(ev,a)
    finally:
        ev.close()
