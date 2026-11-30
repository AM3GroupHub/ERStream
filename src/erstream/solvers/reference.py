# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Differentiable FP64 accuracy oracles, for tests/validation only.

Units: eV, angstrom, electron charge. Periodic ``ewald``/``reference`` is
reciprocal minus Gaussian self minus uniform neutralising background, matching
mace-er (no real-space erfc sum). Cell vectors are rows. ``isolated`` has no
self interaction, images, background or cutoff. No production dispatch uses
this module. Memory/work are O(N^2) or O(N K); use small systems only.
"""
import math

import torch

from erstream.solvers.freespace.solver import COULOMB, check_alpha


def reference_energy_per_atom(r, q, alpha, *, method='isolated', cell=None,
                              accuracy=1e-14, k_cutoff=None):
    """Return differentiable atom energies; sum before differentiating.

    ``accuracy`` sets exp(-k_cutoff^2/(4 alpha^2)); it bounds the Gaussian
    envelope, not the total truncation error. Converge k_cutoff for validation.
    Reciprocal-vector membership is fixed during differentiation (cell strain
    derivatives are local to that membership). Only 3D periodicity is exposed.
    """
    alpha = check_alpha(alpha)
    if r.dtype != torch.float64 or q.dtype != torch.float64:
        raise ValueError('reference requires FP64 positions and charges')
    if r.ndim != 2 or r.shape[1] != 3 or q.shape != (len(r),) or q.device != r.device:
        raise ValueError('matching (N,3) positions and (N,) charges required')
    if method == 'isolated':
        if cell is not None or k_cutoff is not None:
            raise ValueError('isolated reference has no cell or k cutoff')
        r2 = (r[:, None] - r[None, :]).square().sum(-1)
        x = alpha**2 * r2
        small = x < 1e-4
        safe = torch.where(small, torch.ones_like(r2), r2).sqrt()
        y = x.clamp_max(1e-4)
        series = (2 * alpha / math.sqrt(math.pi)) * (1-y/3+y**2/10-y**3/42+y**4/216)
        kernel = torch.where(small, series, torch.erf(alpha * safe) / safe)
        kernel = kernel.masked_fill(torch.eye(len(q), dtype=torch.bool, device=q.device), 0)
        return 0.5 * COULOMB * q * (kernel @ q)
    if method not in ('ewald', 'reference'):
        raise ValueError('reference method must be isolated, ewald or reference')
    if cell is None or cell.shape != (3, 3) or cell.dtype != r.dtype or cell.device != r.device:
        raise ValueError('periodic reference requires a matching FP64 (3,3) cell')
    if not bool(torch.isfinite(cell).all()) or abs(float(torch.linalg.det(cell).detach())) < 1e-12:
        raise ValueError('finite nonsingular cell required')
    if not 0 < accuracy < 1:
        raise ValueError('accuracy must be in (0,1)')
    cutoff = 2 * alpha * math.sqrt(-math.log(accuracy)) if k_cutoff is None else float(k_cutoff)
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError('finite positive k_cutoff required')
    # For skew cells |m_i| = |k . a_i|/(2 pi) <= cutoff |a_i|/(2 pi).
    bounds = torch.ceil(cutoff * cell.detach().norm(dim=1) / (2 * math.pi)).long().tolist()
    axes = [torch.arange(-b, b+1, dtype=r.dtype, device=r.device) for b in bounds]
    miller = torch.cartesian_prod(*axes)
    miller = miller[(miller != 0).any(1)]
    k = (2 * math.pi) * (miller @ torch.linalg.inv(cell).T)
    k2 = k.square().sum(1)
    keep = k2.detach() <= cutoff**2
    k, k2 = k[keep], k2[keep]
    weights = torch.exp(-k2 / (4 * alpha**2)) / k2
    phase = r @ k.T
    c, s = phase.cos(), phase.sin()
    structure_c, structure_s = q @ c, q @ s
    volume = torch.linalg.det(cell).abs()
    atom = (2 * math.pi / volume) * q * ((c * structure_c + s * structure_s) * weights).sum(1)
    atom = atom - (alpha / math.sqrt(math.pi)) * q.square()
    atom = atom - math.pi * q * q.sum() / (2 * alpha**2 * volume)
    return COULOMB * atom


class ReferenceTerm(torch.nn.Module):
    """Single-frame mace-er term interface for validation evaluators."""
    check_cell = True

    def __init__(self, alpha, method='isolated', **settings):
        super().__init__()
        if method not in ('isolated', 'ewald', 'reference'):
            raise ValueError('reference method must be isolated, ewald or reference')
        self.alpha, self.method, self.settings = check_alpha(alpha), method, settings
        self.needs_cell = method != 'isolated'
        self.pbc = (self.needs_cell,) * 3

    def set_k_vectors(self, cell=None):
        return None

    def forward(self, coord, charge, box=None, mask=None):
        if coord.ndim != 3 or coord.shape[0] != 1:
            raise ValueError('one reference frame required')
        q = charge.reshape(-1)
        if mask is not None:
            q = q * mask.reshape(-1).to(q.dtype)
        cell = box.reshape(3, 3) if self.needs_cell and box is not None else None
        atom = reference_energy_per_atom(coord[0], q, self.alpha, method=self.method,
                                         cell=cell, **self.settings)
        return atom.reshape(1, -1, 1)
