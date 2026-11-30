# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
import pytest
import torch

from erstream.solvers.dist_pme import simulate
from erstream.solvers.lean_pme import _lean_single
from erstream.solvers.lr_global import long_range_global


@pytest.mark.parametrize('compute_virial', [False, True])
@pytest.mark.parametrize('world', [1, 2, 3])
@pytest.mark.parametrize('mesh', [(12, 12, 12), (13, 11, 10)])
def test_distributed_pme_cpu(world, mesh, compute_virial):
    gen = torch.Generator().manual_seed(91)
    r = torch.rand(13, 3, generator=gen, dtype=torch.float64) * 10
    q = torch.randn(13, generator=gen, dtype=torch.float64)
    cell = torch.tensor([[10., 0, 0], [1, 11, 0], [0.5, 0.2, 12]], dtype=torch.float64)
    got = simulate(r, q, cell, 0.6, mesh, 4, list(torch.arange(len(r)).tensor_split(world)), compute_virial)
    want = _lean_single(r, q, cell, 0.6, mesh, 4, need_force=True, need_virial=compute_virial)
    for a, b in zip(got[:3], want[:3]):
        torch.testing.assert_close(a, b, atol=2e-12, rtol=2e-12)

    if compute_virial:
        torch.testing.assert_close(got[3], want[3], atol=2e-12, rtol=2e-12)


class QuadraticTerm(torch.nn.Module):
    def forward(self, r, q, cell):
        return q.square() + q * r.square().sum(-1)


def test_global_virial_off_has_no_strain_adjoint(monkeypatch):
    """The default global solve differentiates only coordinates and raw charge."""
    r = torch.randn(7, 3, dtype=torch.float64)
    q = torch.randn(7, dtype=torch.float64)
    cell = torch.eye(3, dtype=torch.float64) * 12
    grad = torch.autograd.grad
    calls = []

    class UnstrainedTerm(QuadraticTerm):
        def forward(self, coord, charge, h):
            assert h.data_ptr() == cell.data_ptr()
            assert not h.requires_grad
            assert coord.is_leaf and charge.grad_fn is not None
            return super().forward(coord, charge, h)

    def record_grad(outputs, inputs, *args, **kwargs):
        calls.append(tuple(inputs))
        assert len(inputs) == 2
        assert not kwargs.get('create_graph', False)
        assert not kwargs.get('retain_graph', False)
        return grad(outputs, inputs, *args, **kwargs)

    monkeypatch.setattr(torch.autograd, 'grad', record_grad)
    out = long_range_global(r, cell, q, 'cpu', torch.float64, term=UnstrainedTerm())
    assert len(calls) == 1
    assert 'virial_long_range' not in out


@pytest.mark.parametrize('compute_virial', [False, True])
@pytest.mark.parametrize('total', [0., 1.5])
@pytest.mark.parametrize('charge_filter', [None, (0.5, 0.1)])
def test_global_projection_vs_mace(total, charge_filter, compute_virial):
    from mace_er.nvalchemi.driver import _long_range_global
    r = torch.randn(7, 3, dtype=torch.float64)
    q = torch.randn(7, dtype=torch.float64)
    cell = torch.eye(3, dtype=torch.float64) * 12
    kw = dict(total_charge=total, term=QuadraticTerm(), charge_filter=charge_filter, compute_virial=compute_virial)
    want = _long_range_global(r, cell, q, r.device, r.dtype, **kw)
    got = long_range_global(r, cell, q, r.device, r.dtype, **kw)
    for key in want:
        torch.testing.assert_close(got[key], want[key], atol=1e-13, rtol=1e-13)


def test_free_space_fft_vs_direct():
    from erstream.solvers.freespace.fft_solver import FreeSpaceFFT
    from erstream.solvers.freespace.split import gaussian_kernel
    from erstream.solvers.freespace.solver import ALPHA, COULOMB
    gen = torch.Generator().manual_seed(82)
    r = torch.rand(20, 3, generator=gen, dtype=torch.float64) * 5
    q = torch.randn(20, generator=gen, dtype=torch.float64)
    solver = FreeSpaceFFT(near_backend='cpu')
    phi, force = solver.solve(r, q)
    dr = r[:, None] - r[None, :]
    v, sl = gaussian_kernel(dr.square().sum(-1), ALPHA)
    v.fill_diagonal_(0); sl.fill_diagonal_(0)
    expected_phi = COULOMB * (v * q[None, :]).sum(1)
    expected_force = -COULOMB * q[:, None] * ((sl * q[None, :])[:, :, None] * dr).sum(1)
    torch.testing.assert_close(phi, expected_phi, atol=3e-4, rtol=3e-4)
    torch.testing.assert_close(force, expected_force, atol=3e-4, rtol=3e-4)


@pytest.mark.parametrize('chunk', [1, 7, 64])
def test_exact_isolated_against_independent_dense_autograd(chunk):
    from erstream.solvers.freespace.exact import ExactIsolated
    from erstream.solvers.freespace.solver import ALPHA, COULOMB
    gen = torch.Generator().manual_seed(192)
    r = (torch.rand(23, 3, generator=gen, dtype=torch.float64) * 8).requires_grad_()
    q = torch.randn(23, generator=gen, dtype=torch.float64).requires_grad_()
    distance = (r[:, None] - r[None, :]).square().sum(-1)
    eye = torch.eye(len(q), dtype=torch.bool)
    radius = distance.masked_fill(eye, 1).sqrt()
    kernel = (torch.erf(ALPHA * radius) / radius).masked_fill(eye, 0)
    energy = COULOMB / 2 * (q[:, None] * q[None, :] * kernel).sum()
    grad_r, grad_q = torch.autograd.grad(energy, (r, q))
    phi, force = ExactIsolated(chunk=chunk).solve(r, q)
    torch.testing.assert_close(phi, grad_q, atol=1e-12, rtol=0)
    torch.testing.assert_close(force, -grad_r, atol=1e-12, rtol=0)
    torch.testing.assert_close((q * phi).sum() / 2, energy, atol=1e-12, rtol=0)


def test_isolated_selection_and_projected_adjoint():
    from erstream.solvers.freespace.exact import IsolatedSolver
    from erstream.solvers.freespace.term import FFTIsolatedTerm, fast_long_range
    solver = IsolatedSolver(exact_threshold=20)
    assert solver.chosen_method(20) == 'exact'
    assert solver.chosen_method(21) == 'split'
    assert IsolatedSolver(method='split').chosen_method(1) == 'split'
    term = FFTIsolatedTerm(0.6, method='exact', exact_chunk=3)
    r = torch.randn(8, 3, dtype=torch.float64)
    q = torch.randn(8, dtype=torch.float64)
    from mace_er.nvalchemi.driver import _long_range_global
    want = _long_range_global(r, torch.zeros(3, 3, dtype=torch.float64), q, r.device, r.dtype,
                              total_charge=1.5, term=term)
    got = fast_long_range(term, r, q, 1.5)
    for key in want:
        torch.testing.assert_close(got[key], want[key], atol=1e-12, rtol=0)
    assert term.solver.last['method'] == 'exact'
