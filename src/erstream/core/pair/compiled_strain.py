# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Compiled centering and packed symmetric/default or nine-lane strain for compiled epilogues.
"""
from functools import lru_cache

import torch


def _center(g, positions):
    return g[1:].permute(1, 0, 2) - positions[:, :, None] * g[0][:, None, :]


@lru_cache(None)
def _compiled_center():
    return torch.compile(_center, backend='inductor', fullgraph=True, dynamic=True,
                         options={'triton.cudagraphs': False})


@torch.library.custom_op('erstream_chain::center', mutates_args=())
def _centering(g: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    return _compiled_center()(g.detach(), positions.detach())


@_centering.register_fake
def _centering_fake(g, positions):
    return g.new_empty((positions.shape[0], 3, 3))


@lru_cache(None)
def _directions(dtype, device):
    return torch.eye(9, dtype=dtype, device=device).reshape(9, 3, 3)


def tile_pair(q_own, x, vec, P, P_own):
    """Keep selected sequential reverses and the original library double backward.
    """
    from erstream.core import born
    if q_own.ndim != 1 or vec.ndim != 2 or vec.shape[1] != 3 or vec.dtype != torch.float64:
        raise ValueError('compiled_epilogues: raw charge vector and FP64 (E,3) geometry required')
    q = q_own.double()
    weights = torch.cat([torch.ones(1, len(q), dtype=q.dtype, device=q.device), P_own.t().to(q.dtype)])
    g = born._vjps(q, x, weights).double()
    T = _centering(g, P.double())
    seed = torch.zeros_like(q, requires_grad=True)
    first, = torch.autograd.grad(q, vec, grad_outputs=seed, retain_graph=True, create_graph=True)
    strain = torch.einsum('ea,eb->ab', vec.detach().to(first.dtype), first)
    pairs = [(a,b) for a in range(3) for b in range(3) if b >= a or not born.SYMMETRIC_U]
    directions = _directions(strain.dtype, strain.device)
    rows = {(a,b): torch.autograd.grad(strain, seed, grad_outputs=directions[3*a+b],
                                     retain_graph=True)[0] for a,b in pairs}
    return T, torch.stack([rows[(min(a,b), max(a,b)) if born.SYMMETRIC_U else (a,b)]
                           for a in range(3) for b in range(3)], dim=1).reshape(-1, 3, 3).double()
