# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Independent energy finite differences, not parity with the same force formula.

Directions have maximum atom displacement one angstrom per unit parameter; radial is
uniform scaling about the geometric centre. Fixed-charge and charge-only checks use a
single-device solver oracle on the same mesh lattice.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Barrier

import numpy as np
import pytest
import torch
from ase import Atoms

from erstream import build_evaluator
from erstream.solvers.freespace.distributed import DistributedFreeSpaceFFT
from erstream.solvers.freespace.exact import IsolatedSolver
from test_model_pipeline import model_path  # noqa: F401
from test_open import SimOps
from tools.build_droplet import build_droplet


def directions(r, subsets=2, subset_size=16, seed=17, cartesian=True):
    gen = torch.Generator(device=r.device).manual_seed(seed)
    for sample in range(subsets):
        ids = torch.randperm(len(r), generator=gen, device=r.device)[:min(len(r), subset_size)]
        v = torch.zeros_like(r)
        v[ids] = torch.randn((len(ids), 3), generator=gen, device=r.device, dtype=r.dtype)
        v /= torch.linalg.vector_norm(v, dim=1).max()
        yield f'subset{sample}_random', v, ids.tolist()
        if cartesian:
            for axis in range(3):
                w = torch.zeros_like(r)
                w[:, axis] = v[:, axis]
                w /= torch.linalg.vector_norm(w, dim=1).max()
                yield f'subset{sample}_{"xyz"[axis]}', w, ids.tolist()
    radial = r - r.mean(0)
    radius = torch.linalg.vector_norm(radial, dim=1).max()
    if radius == 0:
        raise ValueError('radial direction requires a nonzero droplet radius')
    yield 'radial', radial / radius, None


@contextmanager
def disabled_long_range(ev):
    """Disable the term, including dq, without changing the network or force path.

    Choosing exact prevents workers entering split collectives; their normal
    step and pass2 reductions still run. Restore even on a diagnostic failure.
    """
    solver = ev.ev.term.solver
    method, solve = solver.method, solver.exact.solve
    solver.method = 'exact'
    solver.exact.solve = lambda r, q, **kw: (torch.zeros_like(q), torch.zeros_like(r))
    try:
        yield
    finally:
        solver.method, solver.exact.solve = method, solve


def mesh_state(solver):
    box = solver.split.box
    if box is None:
        return None
    return dict(origin=box['origin'].tolist(), shape=list(box['shape']),
                padded=list(box['padded']), replans=solver.split.replans)


def snapshot(ev, r):
    energy, force = ev(r)
    out = dict(energy=float(energy), force=force.detach().clone())
    for key in ('energy_short_range', 'energy_long_range', 'raw_charge', 'charge', 'dE_dq'):
        value = ev.ev.results[key]
        out[key] = value.detach().clone() if isinstance(value, torch.Tensor) else float(value)
    out['mesh_state'] = mesh_state(ev.ev.term.solver)
    out['near_directed_pairs'] = ev.ev.term.solver.last.get('near_directed_pairs')
    out['outside_atoms'] = ev.ev.term.solver.last.get('outside')
    return out


def result(component, fd, analytic, *, atol, rtol, **meta):
    fd, analytic = float(fd), float(analytic)
    error = abs(fd - analytic)
    tolerance = atol + rtol * max(abs(fd), abs(analytic))
    return dict(kind='finite_difference', component=component, dE_fd=fd, minus_F_dot_dr=analytic,
                absolute_error=error, relative_error=error / max(abs(fd), abs(analytic), 1e-30),
                tolerance=tolerance, passed=bool(np.isfinite(error) and error <= tolerance),
                units='eV/angstrom', **meta)


def check_evaluator(ev, r, *, vectors, steps=(1e-3, 1e-4), atol=5e-6, rtol=5e-5, emit=None):
    """Return rows plus base snapshot; never retain graphs or aliased force arrays."""
    rows = []
    def add(row):
        rows.append(row)
        if emit:
            emit(row)
    base = snapshot(ev, r)
    with disabled_long_range(ev):
        sr = snapshot(ev, r)
    # Independent fixed-charge oracle uses the *same* lattice, rather than
    # replanning at each +/- displacement (which changes the energy function).
    policy = ev.ev.term.solver
    old = policy.split
    keys = ('beta', 'spacing', 'cutoff', 'margin', 'core_quantile', 'max_outside_fraction',
            'chunk', 'near_backend', 'block', 'max_grid_points')
    oracle = IsolatedSolver(method=policy.chosen_method(len(r)), exact_chunk=policy.exact.chunk,
                            exact_backend=policy.exact.backend, **{k: getattr(old, k) for k in keys})
    if old.box is not None:
        b = old.box
        oracle.split.box_state = dict(n=len(r), origin=b['origin'].tolist(), shape=b['shape'],
                                      padded=b['padded'], core_radius=b['core_radius'], half_width=b['half_width'])
    phi0, fixed_force = oracle.solve(r, base['charge'])
    adjoint_force = base['force'] - sr['force'] - fixed_force
    lr_force = base['force'] - sr['force']
    add(dict(kind='decomposition', fixed_charge_execution='single-device solver oracle',
             full_energy=base['energy'], short_range_energy=sr['energy'],
             long_range_energy=base['energy_long_range'],
             fixed_charge_energy=float(.5 * torch.dot(base['charge'], phi0)),
             charge_adjoint_force_norm=float(adjoint_force.norm()),
             raw_charge_adjoint_norm=float(base['dE_dq'].norm()),
             backbone_dtype=str(next(ev.model.model.node_embedding.parameters()).dtype),
             readout_dtype=str(next(ev.model.model.readouts.parameters()).dtype),
             response=(ev.plan or {}).get('response'), mesh_state=base['mesh_state'],
             outside_atoms=base['outside_atoms']))
    for name, v, ids in vectors:
        for h in steps:
            plus, minus = snapshot(ev, r + h * v), snapshot(ev, r - h * v)
            pp, _ = oracle.solve(r + h * v, base['charge'])
            pm, _ = oracle.solve(r - h * v, base['charge'])
            # Vary only q(r) at fixed coordinates. This covers projection and
            # any trained filter independently of the production dq VJP.
            qp, _ = oracle.solve(r, plus['charge'])
            qm, _ = oracle.solve(r, minus['charge'])
            fd = lambda key: (plus[key] - minus[key]) / (2 * h)
            fixed_fd = .5 * torch.dot(base['charge'], pp - pm) / (2 * h)
            charge_fd = .5 * (torch.dot(plus['charge'], qp) - torch.dot(minus['charge'], qm)) / (2 * h)
            raw_fd = torch.dot(base['dE_dq'], plus['raw_charge'] - minus['raw_charge']) / (2 * h)
            project = lambda f: -(f * v).sum()
            box = policy.split.box
            knot_crossings = 0
            if box is not None and oracle.method == 'split':
                hi = torch.floor((r + h * v - box['origin']) / old.spacing)
                lo = torch.floor((r - h * v - box['origin']) / old.spacing)
                knot_crossings = int((hi != lo).any(1).sum())
            meta = dict(direction=name, subset=ids, step_A=h, mesh_knot_crossing_atoms=knot_crossings,
                        near_pair_count_changed=plus['near_directed_pairs'] != minus['near_directed_pairs'],
                        outside_count_changed=plus['outside_atoms'] != minus['outside_atoms'],
                        mesh_changed=plus['mesh_state'] != base['mesh_state'] or minus['mesh_state'] != base['mesh_state'])
            for component, numerical, analytic in (
                ('full', fd('energy'), project(base['force'])),
                ('short_range', fd('energy_short_range'), project(sr['force'])),
                ('long_range', fd('energy_long_range'), project(lr_force)),
                ('long_range_fixed_charge', fixed_fd, project(fixed_force)),
                ('charge_adjoint', charge_fd, project(adjoint_force)),
                ('raw_charge_adjoint', raw_fd, project(adjoint_force)),
                ('lr_chain_rule', fd('energy_long_range'), fixed_fd + charge_fd),
            ):
                row = result(component, numerical, analytic, atol=atol, rtol=rtol, **meta)
                if component == 'lr_chain_rule':
                    row['analytic_kind'] = 'fixed-coordinate plus fixed-charge finite differences'
                add(row)
    return rows, base


@pytest.mark.parametrize('method', ['exact', 'split'])
@pytest.mark.parametrize('tiles', [1, 2])
@pytest.mark.parametrize('response', ['recompute', 'retain'])
def test_model_energy_force_finite_differences(model_path, method, tiles, response):
    data = build_droplet(18, density=1.0, seed=11)
    # Cardinal Lagrange assignment is only C0 at mesh knots. Use a generic
    # lattice phase for the differentiable FD regression; knot crossings are
    # reported by the diagnostic, not silently assigned a loose tolerance.
    data['positions'] += np.array([.123, .231, .347])
    atoms = Atoms(numbers=data['numbers'], positions=data['positions'])
    ev = build_evaluator(model_path, atoms, devices=['cpu'], precision='fp64', cueq=False,
        tiles=tiles, response=response, warmup=False,
        solver_kwargs=dict(method=method, near_backend='cpu', spacing=.7, margin=2))
    try:
        r = torch.tensor(atoms.positions)
        rows, base = check_evaluator(ev, r, vectors=list(directions(r, subsets=1, subset_size=4)),
                                    steps=[1e-4, 3e-5], atol=2e-7, rtol=2e-5)
        failures = [row for row in rows if row.get('passed') is False]
        assert not failures, failures
        assert rows[0]['charge_adjoint_force_norm'] > 1e-7
        assert base['charge'].abs().max() > 1e-4
        assert not any(row.get('mesh_changed') for row in rows)
    finally:
        ev.close()


@pytest.mark.parametrize('world', [1, 2, 3, 8])
def test_distributed_split_independent_energy_fd(world):
    torch.manual_seed(516)
    r = torch.rand(11, 3, dtype=torch.float64) * 7
    r[0] = 0
    r[-1] = r.new_tensor([12., 0., 0.])  # Near cutoff crossing during the FD.
    r += r.new_tensor([.123, .231, .347])
    q0 = torch.randn(11, dtype=torch.float64)
    # Smooth, position-dependent neutral charge function: tests both direct
    # coordinate force and phi*dq/dr, without a model/backward self-reference.
    def charges(pos):
        raw = q0 + .1 * pos.square().sum(1)
        return raw - raw.mean()
    v = r - r.mean(0); v /= v.norm(dim=1).max()
    barrier, slots = Barrier(world), [None] * world
    solvers = [DistributedFreeSpaceFFT(SimOps(rank, world, barrier, slots),
               near_backend='cpu', spacing=.7, margin=2, chunk=4) for rank in range(world)]
    def solve(pos):
        q = charges(pos)
        with ThreadPoolExecutor(world) as pool:
            answers = list(pool.map(lambda s: s.solve(pos, q), solvers))
        for phi, force in answers[1:]:
            torch.testing.assert_close(phi, answers[0][0], atol=2e-12, rtol=2e-12)
            torch.testing.assert_close(force, answers[0][1], atol=2e-12, rtol=2e-12)
        phi, force = answers[0]
        return .5 * (q * phi).sum(), force, phi
    _, force, phi = solve(r)
    force = force - .2 * (phi - phi.mean())[:, None] * r
    h = 1e-4
    ep = solve(r + h * v)[0]; em = solve(r - h * v)[0]
    torch.testing.assert_close((ep - em) / (2 * h), -(force * v).sum(), atol=2e-7, rtol=2e-7)


def test_near_cutoff_energy_is_continuous():
    # Isolate a near-cutoff crossing from the mesh: same two atoms, both sides
    # of the cutoff. The old hard energy truncation diverges as 1/h here.
    r = torch.tensor([[0., 0., 0.], [12., .0, .0]], dtype=torch.float64)
    q = torch.tensor([1., -1.], dtype=torch.float64)
    v = torch.tensor([[0., 0., 0.], [1., 0., 0.]], dtype=torch.float64)
    s = IsolatedSolver(method='split', near_backend='cpu', spacing=.7, margin=2)
    _, f = s.solve(r, q)
    h = 1e-5
    pp = s.solve(r + h * v, q)[0]; pm = s.solve(r - h * v, q)[0]
    fd = .5 * torch.dot(q, pp - pm) / (2 * h)
    torch.testing.assert_close(fd, -(f * v).sum(), atol=3e-6, rtol=0)


def test_switch_value_and_slope_are_consistent():
    from erstream.solvers.freespace.split import correction_kernel, near_kernel
    r = torch.tensor([0., .01, 5., 10.8, 11.1, 11.9, 12., 12.1], dtype=torch.float64)
    r2 = r.square().requires_grad_()
    value, slope = near_kernel(r2, .25, 12.)
    derivative, = torch.autograd.grad(value.sum(), r2)
    torch.testing.assert_close(2 * derivative, slope, atol=2e-13, rtol=2e-11)
    torch.testing.assert_close(value[:4], correction_kernel(r2[:4], .25)[0], atol=0, rtol=0)
    assert torch.equal(value[-2:], torch.zeros(2))
    assert torch.equal(slope[-2:], torch.zeros(2))


def test_diagnostic_detects_missing_charge_adjoint(model_path, monkeypatch):
    import erstream.solvers.freespace.term as term
    original = term.fast_long_range
    def missing_adjoint(*args, **kwargs):
        out = original(*args, **kwargs)
        out['dE_dq'] = torch.zeros_like(out['dE_dq'])
        return out
    monkeypatch.setattr(term, 'fast_long_range', missing_adjoint)
    atoms = Atoms('HOHH', positions=[[0., 0., 0.], [.9, .2, 0.], [0., 1., 0.], [1., 1., .5]])
    ev = build_evaluator(model_path, atoms, devices=['cpu'], tiles=2, precision='fp64', cueq=False,
                         warmup=False, solver_kwargs=dict(method='exact'))
    try:
        r = torch.tensor(atoms.positions)
        rows, _ = check_evaluator(ev, r, vectors=list(directions(r, subsets=0)), steps=[1e-4],
                                  atol=1e-7, rtol=1e-5)
        failed = {row['component'] for row in rows if row.get('passed') is False}
        assert {'full', 'long_range', 'charge_adjoint'} <= failed
    finally:
        ev.close()


def test_near_cuda_compiles_offline(tmp_path, monkeypatch):
    triton = pytest.importorskip('triton')
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    from erstream.solvers.freespace.near_triton import _directed_kernel
    monkeypatch.setenv('TRITON_CACHE_DIR', str(tmp_path / 'triton'))
    signature = {name: '*fp64' if name in ('R', 'Q', 'PHI', 'FORCE') else '*i64'
                 for name in _directed_kernel.arg_names[:9]}
    signature.update({name: 'i64' for name in ('N', 'SY', 'SZ', 'SX')})
    source = ASTSource(_directed_kernel, signature, constexprs=dict(CUTOFF=12., BETA=.25,
                       ALPHA_VALUE=.6, COULOMB_VALUE=14.399645351950541, BLOCK=128))
    kernel = triton.compile(source, target=GPUTarget('cuda', 100, 32), options=dict(enable_fp_fusion=False))
    assert 'ptx' in kernel.asm and 'cubin' in kernel.asm


@pytest.mark.gpu
def test_near_cuda_cutoff_force():
    if not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    from erstream.solvers.freespace.near_bins import near_cpu
    from erstream.solvers.freespace.near_triton import near_cuda
    host = torch.tensor([[0., 0., 0.], [10.8, 0., 0.], [11.1, 0., 0.],
                         [11.9, .01, 0.], [12., 0., 0.]], dtype=torch.float64)
    q = torch.tensor([1., -.3, -.2, -.4, -.1], dtype=torch.float64)
    reference = near_cpu(host, q, 12., .25)
    r, q = host.cuda(), q.cuda()
    energy, phi, force, _ = near_cuda(r, q, 12., .25)
    torch.cuda.synchronize(r.device)
    for got, want in zip((energy, phi, force), reference[:3]):
        torch.testing.assert_close(got.cpu(), want, atol=2e-12, rtol=2e-12)
    v = torch.zeros_like(r); v[-1, 0] = 1.
    h = 1e-5
    ep = near_cuda(r + h * v, q, 12., .25)[0]
    em = near_cuda(r - h * v, q, 12., .25)[0]
    torch.testing.assert_close((ep - em) / (2 * h), -(force * v).sum(), atol=2e-8, rtol=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize('world', [1, 2, 8])
def test_fd_actual_water_cuda(gpu_inputs, world, gpu_head):
    model, atoms = gpu_inputs
    if torch.cuda.device_count() < world:
        pytest.skip(f'requires {world} CUDA devices')
    if any(atoms.pbc):
        pytest.skip('requires isolated --structure')
    for method in ['exact', 'split']:
        # At least one tile per device, and two decompositions per world size.
        for grid in [g for g in (1, 2, 3) if g ** 3 >= world][:2]:
            ev = build_evaluator(model, atoms, devices=list(range(world)), precision='fp64',
                                tiles=grid, warmup=False, head=gpu_head,
                                solver_kwargs=dict(method=method, spacing=.7))
            try:
                r = torch.tensor(atoms.positions, device=ev.home)
                rows, _ = check_evaluator(ev, r, vectors=list(directions(r, 1, 8)), steps=[1e-3, 1e-4])
                failures = [row for row in rows if row.get('passed') is False]
                assert not failures, dict(world=world, method=method, grid=grid, failures=failures)
            finally:
                ev.close()
