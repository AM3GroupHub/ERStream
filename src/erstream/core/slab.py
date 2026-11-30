# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Fixed padded-cell slabs, using the pinned mace-er geometry conventions."""
import math

import torch


def prepare_slab(positions, cell, pbc, *, open_axis_length=None, cutoff=0.0):
    """Unwrap across the largest vacuum gap; retain the real padded cell."""
    from mace_er.lr.term import LongRangeEnergy
    from mace_er.lr.reference.ewald_torch import open_axis_normal
    if open_axis_length is not None and (not math.isfinite(open_axis_length) or open_axis_length <= 0):
        raise ValueError('slab_open_axis_length must be finite and positive')
    r = torch.as_tensor(positions, dtype=torch.float64)
    h = torch.as_tensor(cell, dtype=torch.float64, device=r.device).reshape(1, 3, 3)
    if not bool(torch.isfinite(h).all()) or float(torch.linalg.det(h)[0]) <= 0:
        raise ValueError('slab cell must be finite, right-handed and non-degenerate')
    term = LongRangeEnergy(slab_correction=True, pbc=pbc, slab_open_axis_length=open_axis_length)
    flags = torch.ones(1, dtype=torch.bool, device=r.device)
    r, h = term._prepare_slabs(r, h, torch.tensor([pbc], device=r.device),
                              torch.zeros(len(r), dtype=torch.long, device=r.device), flags, flags)
    axis = list(pbc).index(False)
    normal = open_axis_normal(h[0], axis)
    z = r @ normal
    vacuum = (h[0, axis] @ normal) - (z.max() - z.min())
    # With this guard the all-periodic candidate topology has no open-axis
    # image edges, and exactly equals the slab's local graph.
    if float(vacuum) <= cutoff:
        raise ValueError('slab vacuum gap must exceed rcut + skin for the periodic tile topology')
    return r, h[0]


def slab_fractional(r, cell, axis):
    """Periodic in-plane owners; split the occupied open-axis range, not vacuum."""
    raw = r @ torch.linalg.inv(cell)
    frac = raw - torch.floor(raw)
    z = raw[:, axis]
    frac[:, axis] = ((z - z.min()) / (z.max() - z.min()).clamp_min(1e-9)).clamp(0, 1)
    return frac


def moments(r, q, cell, axis, own=None):
    from mace_er.lr.reference.ewald_torch import open_axis_normal
    z = r @ open_axis_normal(cell, axis)
    if own is not None:
        z, q = z[own], q[own]
    return torch.stack([q.sum(), (q * z).sum(), (q * z.square()).sum()])


def allreduce_moments(comm, r, q, own, cell, axis):
    """One global Q, M_n, S_n reduction over disjoint owner atoms."""
    import torch.distributed as dist
    value = moments(r, q, cell, axis, own).detach()
    work = dist.all_reduce(value, op=dist.ReduceOp.SUM, async_op=True)
    comm.wait(work, getattr(comm, 'check', None))
    return value


class SlabTerm(torch.nn.Module):
    """3D PME plus YB/Ballenegger correction, differentiated before pass 2."""
    def __init__(self, base, axis):
        super().__init__()
        self.base, self.axis = base, axis
        self.global_moments = None

    def forward(self, coord, charge, cell):
        from mace_er.lr.reference.ewald_torch import open_axis_normal
        from mace_er.lr.term import COULOMB_CONSTANT_EV_A
        energy = self.base(coord, charge, cell)
        r, q, h = coord.reshape(-1, 3), charge.reshape(-1), cell.reshape(3, 3)
        normal = open_axis_normal(h, self.axis)
        z = r @ normal
        m = moments(r, q, h, self.axis)
        if self.global_moments is not None:
            # Collective forward values; the full-system autograd derivative
            # remains on rank 0, where charge projection and pass 2 are driven.
            m = m + (self.global_moments.to(m) - m.detach())
        Q, M, _ = m.unbind()
        length = h[self.axis] @ normal
        correction = (2 * math.pi * COULOMB_CONSTANT_EV_A / torch.linalg.det(h).abs()) * (
            q * z * M - Q * q * z.square() - q * Q * length.square() / 12)
        return energy + correction.reshape(energy.shape)
