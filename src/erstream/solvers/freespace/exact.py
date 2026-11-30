# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Exact isolated erf sums; existing streamed Triton kernel or bounded Torch chunks."""
import torch

from erstream.solvers.freespace.solver import ALPHA, COULOMB, check_alpha
from erstream.solvers.freespace.split import gaussian_kernel


class ExactIsolated:
    def __init__(self, chunk=128, backend='auto', *, alpha=ALPHA):
        self.alpha = check_alpha(alpha)
        if int(chunk) < 1 or backend not in ('auto', 'torch', 'triton'):
            raise ValueError('exact_chunk must be positive; exact_backend must be auto, torch or triton')
        self.chunk, self.backend = int(chunk), backend
        self.devices = None
        self.last = {}

    @torch.no_grad()
    def solve(self, r, q, profile=False):
        if r.dtype != torch.float64 or q.dtype != torch.float64:
            raise ValueError('exact isolated solver requires FP64 positions and charges')
        n = len(q)
        phi, force = torch.empty_like(q), torch.empty_like(r)
        ids = torch.arange(n, device=r.device)
        use_triton = self.backend == 'triton' or (self.backend == 'auto' and r.is_cuda)
        for start in range(0, n, self.chunk):
            targets = ids[start:start + self.chunk]
            if use_triton:
                from erstream.solvers.freespace.far_triton import pair_sum
                p, f = pair_sum(r, q, targets, ids, self.alpha, COULOMB)
            else:
                d = r[targets, None, :] - r[None, :, :]
                value, slope = gaussian_kernel(d.square().sum(-1), self.alpha)
                same = targets[:, None] == ids[None, :]
                value.masked_fill_(same, 0)
                slope.masked_fill_(same, 0)
                p = COULOMB * (value * q[None, :]).sum(1)
                f = -COULOMB * q[targets, None] * ((slope * q[None, :])[:, :, None] * d).sum(1)
            phi[targets], force[targets] = p, f
        self.last = dict(method='exact', alpha_inverse_A=self.alpha, backend='triton' if use_triton else 'torch', atoms=n)
        return phi, force


class IsolatedSolver:
    """Size policy only; existing split and pair kernels remain unchanged."""
    def __init__(self, method='auto', exact_threshold=200_000, exact_chunk=128,
                 exact_backend='auto', alpha=ALPHA, **split_kwargs):
        self.alpha = check_alpha(alpha)
        if method not in ('auto', 'exact', 'split') or int(exact_threshold) < 0:
            raise ValueError('method must be auto, exact or split; exact_threshold must be nonnegative')
        from erstream.solvers.freespace.fft_solver import FreeSpaceFFT
        self.method, self.exact_threshold = method, int(exact_threshold)
        self.exact = ExactIsolated(exact_chunk, exact_backend, alpha=self.alpha)
        self.split = FreeSpaceFFT(alpha=self.alpha, **split_kwargs)
        self.devices = self.split.devices
        self.last = {}

    def chosen_method(self, n):
        return ('exact' if n <= self.exact_threshold else 'split') if self.method == 'auto' else self.method

    def solve(self, r, q, profile=False):
        method = self.chosen_method(len(q))
        solver = self.exact if method == 'exact' else self.split
        solver.devices = self.devices
        result = solver.solve(r, q, profile=profile)
        self.last = dict(solver.last, method=method)
        return result
