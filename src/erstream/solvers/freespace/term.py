# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""mace_er long-range term module backed by FreeSpaceFFT (drop-in for the cached isolated term)."""
import torch

from erstream.solvers.freespace.exact import IsolatedSolver


class _FFTPerAtom(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, q, solver, notes):
        phi, force = solver.solve(r.detach(), q.detach(), profile=notes is not None)
        ctx.save_for_backward(phi, force)
        if notes is not None:
            notes.append(dict(solver.last))
        return 0.5 * q.detach() * phi

    @staticmethod
    def backward(ctx, g):
        phi, force = ctx.saved_tensors
        if g.ndim != 1 or g.stride(0) != 0:
            raise RuntimeError('FFT term supports the uniform (sum) cotangent only')
        u = g[:1]
        return -u * force, u * phi, None, None


class FFTIsolatedTerm(torch.nn.Module):
    needs_cell = False
    check_cell = False
    pbc = (False, False, False)
    method = 'isolated-fft'

    def __init__(self, alpha, notes=None, **solver_kwargs):
        super().__init__()
        from erstream.solvers.freespace.solver import check_alpha
        self.alpha = check_alpha(alpha)
        self.solver = IsolatedSolver(alpha=self.alpha, **solver_kwargs)
        self.notes = notes

    def set_k_vectors(self, cell=None):
        return None

    def forward(self, coord, charge, box=None, mask=None):
        nf, n = coord.shape[:2]
        if nf != 1:
            raise ValueError('one isolated system required')
        q = charge.reshape(-1)
        if mask is not None:
            q = q * mask.reshape(-1).to(q.dtype)
        return _FFTPerAtom.apply(coord.reshape(-1, 3), q, self.solver, self.notes).reshape(nf, n, 1)


def fast_long_range(term, r, q_raw, total_charge, charge_filter=None, *, before_solve=None):
    """Global FFT solve with projection and the optional filter's charge VJP.

    The unfiltered route uses phi-mean(phi), without autograd. A filtered
    route differentiates only the charge transform. ``before_solve`` can
    broadcast its final charges to collective workers before the solve.
    """
    if charge_filter is not None:
        # Only the O(N) charge transformation needs a graph. The collective
        # solver supplies its potential as the cotangent of the filtered q.
        from mace_er.fitting.charge import filter_charges
        with torch.enable_grad():
            raw = q_raw.detach().double().requires_grad_(True)
            total = raw.new_tensor([float(total_charge)])
            q = raw + (total[0] - raw.sum()) / len(raw)
            q = filter_charges(q, torch.zeros_like(raw, dtype=torch.long), total, 1, charge_filter)
            if before_solve is not None:
                before_solve(q.detach())
            phi, force = term.solver.solve(r.detach(), q.detach(), profile=term.notes is not None)
            dq, = torch.autograd.grad(q, raw, grad_outputs=phi)
        if term.notes is not None:
            term.notes.append(dict(term.solver.last))
        q = q.detach()
        atom = 0.5 * q * phi
        return {'charge': q, 'energy_long_range': atom.sum(), 'atom_energy_long_range': atom,
                'force_long_range': force, 'dE_dq': dq.detach()}
    n = len(q_raw)
    q_raw = q_raw.detach().double()
    q = q_raw + (float(total_charge) - q_raw.sum()) / n
    phi, force = term.solver.solve(r.detach(), q, profile=term.notes is not None)
    if term.notes is not None:
        term.notes.append(dict(term.solver.last))
    atom = 0.5 * q * phi
    return {'charge': q, 'energy_long_range': atom.sum(), 'atom_energy_long_range': atom,
            'force_long_range': force, 'dE_dq': phi - phi.mean()}
