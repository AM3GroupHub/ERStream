# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Compact SPME spectrum, early virial and donated output storage.

Private overlays are deliberately not imported. ERStream already computes the
half-spectrum virial before inverse FFT in lean_pme._lean_single. Reuse that
arithmetic and shorten the global derivative/output lifetimes instead.
"""
import os

import torch


@torch.no_grad()
def explicit_pme(coord, cell, raw_charge, device, dtype, *, total_charge=0.,
                 term, charge_filter=None, compute_virial=False):
    """Explicit projected cotangent; no native/autograd fallback.
    """
    from mace_er.lr.term import LongRangeEnergy, COULOMB_CONSTANT_EV_A
    from erstream.core.periodic import MaceTermAdapter
    from erstream.solvers.lean_pme import _lean_single

    if type(term) is not MaceTermAdapter or type(term.term) is not LongRangeEnergy:
        raise ValueError('compact PME requires unmodified MaceTermAdapter(LongRangeEnergy)')
    term = term.term
    if charge_filter is not None:
        raise ValueError('compact PME requires charge_filter=None')
    if term.method != 'pme' or term.mesh_dimensions is None or any(x is None for x in term.mesh_dimensions):
        raise ValueError('compact PME requires PME with explicit mesh_dimensions')
    if getattr(term, 'mesh_follow_cell', False):
        raise ValueError('compact PME requires fixed mesh_dimensions (mesh_follow_cell=False)')
    if term.slab_correction or term.pbc not in (None, (True, True, True)):
        raise ValueError('compact PME requires fully periodic, non-slab physics')
    if dtype != torch.float64 or any(t.dtype != torch.float64 for t in (coord, cell, raw_charge)):
        raise ValueError('compact PME requires FP64 geometry, charge and outputs')
    if coord.ndim != 2 or coord.shape[1] != 3 or raw_charge.shape != (len(coord),) or cell.shape != (3, 3):
        raise ValueError('compact PME requires one nonempty (N,3)/(N,)/(3,3) system')
    if not len(coord) or any(t.device != coord.device for t in (cell, raw_charge)):
        raise ValueError('compact PME requires nonempty colocated tensors')
    if abs(float(torch.det(cell))) <= 1e-12:
        raise ValueError('compact PME requires nondegenerate cell')
    if os.environ.get('LEAN_PME_FP32', '0') != '0' or os.environ.get('LEAN_PME_SMOOTH', '0') != '0':
        raise ValueError('compact PME requires unchanged FP64 explicit mesh (no LEAN_PME_FP32/SMOOTH)')
    charge = raw_charge + (total_charge - raw_charge.sum()) / len(raw_charge)
    # Same chunk budget as the general schedule: pme_chunk_bytes, else LEAN_PME_CHUNK_GIB.
    from erstream.solvers.lean_pme import _CHUNK_BYTES
    chunk_bytes = _CHUNK_BYTES.get()
    if chunk_bytes is None:
        chunk_bytes = int(float(os.environ.get('LEAN_PME_CHUNK_GIB', '2')) * (1 << 30))
    energy, dr, dq, virial = _lean_single(coord, charge, cell, term.alpha,
        tuple(term.mesh_dimensions), term.spline_order, need_force=True,
        need_virial=compute_virial, mesh_dtype=torch.float64, chunk_bytes=chunk_bytes)
    # Preserve producer scaling before projection, including nonzero total Q.
    energy = energy * COULOMB_CONSTANT_EV_A
    dq = dq * COULOMB_CONSTANT_EV_A
    out = dict(charge=charge, energy_long_range=energy.sum(),
               force_long_range=-dr * COULOMB_CONSTANT_EV_A,
               dE_dq=dq - dq.sum() / len(dq))
    if compute_virial:
        out['virial_long_range'] = virial * COULOMB_CONSTANT_EV_A
    return out


def donated_outputs(ts, lr, n, compute_virial=False):
    """Consume the LR force; keep T-then-U addition and tile order unchanged.
    """
    force = lr.pop('force_long_range')
    lr.pop('atom_energy_long_range', None)  # Scalar energy already consumed this storage.
    if force.shape != (n, 3) or force.requires_grad or not force.is_contiguous():
        raise ValueError('compact outputs require owned contiguous detached (N,3) LR force')
    if force.dtype != torch.float64:
        raise ValueError('compact outputs require FP64 LR force')
    born = ts.mode[1]
    z = force.new_zeros(n, 3, 3) if born else None
    u = force.new_empty(n, 3, 3) if born else None
    # Every owner appears exactly once; no U entry is read before assignment.
    previous = getattr(ts, 'release_pair_outputs', False)
    ts.release_pair_outputs = True
    try:
        ts.pass2(lr['dE_dq'], compute_virial, force_out=force,
                 born_out=(z, u) if born else None)
    finally:
        ts.release_pair_outputs = previous
    if born:
        z.add_(u)
        del u
        z.mul_(0.5)
        z += lr['charge'].double()[:, None, None] * torch.eye(3, dtype=z.dtype, device=z.device)
    return force, z


SCHEDULES = ('auto', 'general', 'compact')


def resolve(requested, *, has_long_range, pbc, devices, efield, charge_filter, precision,
            report_terms, report_force_terms, pair_schedule, cuda_graphs):
    """Resolve ``execution_schedule`` to ``(schedule, reason)``.

    Explicit ``general``/``compact`` are kept (compact is still admitted by
    :func:`configure`). ``auto`` selects compact only when every condition of the
    compact SPME path holds; otherwise general, with the first unmet condition
    as the recorded reason. Compact is numerically the general schedule's
    arithmetic: identical energy, forces and Z*(pair); virial equal to FP64
    round-off (summed from the half spectrum before the inverse FFT). The PME
    mesh is fixed for the run under every mesh policy, as compact requires.
    """
    if requested not in SCHEDULES:
        raise ValueError('execution_schedule must be auto, general or compact')
    if requested != 'auto':
        return requested, f'explicit execution_schedule={requested}'
    for blocked, reason in (
            (not has_long_range, 'short-range model: no long-range solve'),
            (sum(map(bool, pbc)) != 3, 'compact SPME requires fully periodic boundaries'),
            (devices != 1, 'compact requires one device (several requested: multi-GPU runs the distributed general solve)'),
            (efield is not None, 'compact requires no electric field'),
            (charge_filter is not None, 'compact requires unfiltered charges (checkpoint has a charge filter)'),
            (precision == 'fp32', 'experimental fp32 requires general execution'),
            (report_terms, 'report_terms keeps per-atom long-range storage'),
            (report_force_terms, 'report_force_terms requires general execution'),
            (pair_schedule not in ('one_hop', 'multi_hop'), f'experimental pair_schedule={pair_schedule}'),
            (bool(cuda_graphs), 'cuda_graphs enabled'),
            (os.environ.get('ERS_T2_LAUNCHES', '0') != '0', 'ERS_T2_LAUNCHES requires general execution'),
            (os.environ.get('LEAN_PME_FP32', '0') != '0' or os.environ.get('LEAN_PME_SMOOTH', '0') != '0',
             'LEAN_PME_FP32/LEAN_PME_SMOOTH change the general PME arithmetic')):
        if blocked:
            return 'general', reason
    return 'compact', 'eligible: one device, fully periodic, fixed PME mesh, unfiltered charges, no field'


def configure(backend, schedule, *, periodic, slab, devices):
    """Validate dispatch before warmup; unsupported requests never fall back."""
    if schedule not in ('general', 'compact'):
        raise ValueError('execution_schedule must be general or compact')
    if schedule == 'compact':
        if not getattr(backend, 'has_long_range', True):
            raise ValueError('compact execution requires a long-range model')
        if devices != 1 or slab:
            raise ValueError('compact execution requires single-device, non-slab boundaries')
        if backend.efield is not None:
            raise ValueError('compact execution requires no electric field')
        if periodic and backend.engine.trained_charge_filter is not None:
            raise ValueError('compact PME requires charge_filter=None')
        backend.compact_outputs = True
        if periodic:
            backend.explicit_pme = True
