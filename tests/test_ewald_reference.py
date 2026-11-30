# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Explicit-k and exact isolated validation methods, independent of mesh kernels."""
import math

import pytest
import torch

from erstream.solvers.freespace.solver import COULOMB
from erstream.solvers.reference import ReferenceTerm, reference_energy_per_atom


@pytest.mark.parametrize('alpha', [.3, .6, 1.])
@pytest.mark.parametrize('charged', [False, True])
def test_periodic_reference_mace_and_pme(alpha, charged):
    from erstream.solvers.lean_pme import _lean_single
    from mace_er.lr.reference.ewald_torch import reciprocal_energy_per_atom
    g = torch.Generator().manual_seed(91)
    r = (torch.rand(7, 3, generator=g, dtype=torch.float64) * 8).requires_grad_()
    q = torch.randn(7, generator=g, dtype=torch.float64)
    q = (q-q.mean() + (.2 if charged else 0)).requires_grad_()
    cell = torch.tensor([[10., 0, 0], [1., 11., 0], [.5, .2, 12.]], dtype=torch.float64)
    cutoff = 2*alpha*math.sqrt(-math.log(1e-14))
    atom = reference_energy_per_atom(r, q, alpha, method='ewald', cell=cell)
    want = COULOMB * reciprocal_energy_per_atom(r, q, cell, alpha, cutoff)
    torch.testing.assert_close(atom, want, atol=1e-12, rtol=1e-12)
    dr, dq = torch.autograd.grad(atom.sum(), (r, q))
    tighter = reference_energy_per_atom(r, q, alpha, method='reference', cell=cell, accuracy=1e-16)
    torch.testing.assert_close(tighter, atom, atol=1e-12, rtol=1e-12)
    mesh = tuple(math.ceil(12*alpha*float(length)) for length in cell.norm(dim=1))
    energy, grad_r, grad_q, _ = _lean_single(r, q, cell, alpha, mesh, 6, need_force=True, need_virial=False)
    # Existing PME roundtrip/mesh reference gate: 1e-4 relative, 1e-8 floor.
    for name, got, expected in [('energy', COULOMB*energy.sum(), atom.sum()),
                                 ('force', -COULOMB*grad_r, -dr), ('dE_dq', COULOMB*grad_q, dq)]:
        print(f'periodic alpha={alpha} charged={charged} {name}: {(got-expected).abs().max().item():.12g}')
        torch.testing.assert_close(got, expected, atol=1e-8, rtol=1e-4)
    term = ReferenceTerm(alpha, method='reference')
    torch.testing.assert_close(term(r[None], q[None, :, None], cell).reshape(-1), atom)


@pytest.mark.parametrize('alpha', [.3, .6, 1.])
def test_isolated_reference_coincidence(alpha):
    from mace_er.lr.reference.ewald_torch import isolated_erf_energy_per_atom
    r = torch.tensor([[0., 0, 0], [0., 0, 0], [1e-8, 0, 0], [1., 2, 3]], dtype=torch.float64, requires_grad=True)
    q = torch.tensor([.2, -.3, .1, .7], dtype=torch.float64, requires_grad=True)
    atom = reference_energy_per_atom(r, q, alpha)
    want = COULOMB * isolated_erf_energy_per_atom(r, q, alpha)
    torch.testing.assert_close(atom, want, atol=1e-12, rtol=0)
    grad = torch.autograd.grad(atom.sum(), (r, q), create_graph=True)
    assert all(bool(torch.isfinite(x).all()) for x in grad)
    hess = torch.autograd.grad(grad[0].sum(), r)[0]
    assert bool(torch.isfinite(hess).all())


def test_reference_refusals():
    r = torch.zeros(2, 3, dtype=torch.float64)
    q = torch.ones(2, dtype=torch.float64)
    for settings in [dict(method='pme'), dict(cell=torch.eye(3)), dict(method='ewald'),
                     dict(method='ewald', cell=torch.zeros(3,3,dtype=r.dtype))]:
        with pytest.raises(ValueError):
            reference_energy_per_atom(r, q, .6, **settings)
