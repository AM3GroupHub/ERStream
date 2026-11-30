# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Opt-in shared-tape response with six or nine strain lanes with packed cotangents and outputs."""
import os

import torch


def validate_request(execution_schedule, tiles, compute_born):
    value = os.environ.get('ERS_T2_LAUNCHES', '0')
    if value not in ('0', '1'):
        raise ValueError('ERS_T2_LAUNCHES requires 0 or 1')
    if value == '1':
        for valid, condition in ((execution_schedule == 'general', 'execution_schedule=general'),
                                 (bool(tiles), 'explicit nonzero tiles'),
                                 (compute_born, 'compute_born=True')):
            if not valid:
                raise ValueError('ERS_T2_LAUNCHES requires ' + condition)


def select(ts, general):
    value = os.environ.get('ERS_T2_LAUNCHES', '0')
    if value not in ('0', '1'):
        raise ValueError('ERS_T2_LAUNCHES requires 0 or 1')
    compiled = getattr(getattr(getattr(getattr(ts, 'fwd', None), 'eng', None), 'model', None),
                       '_compiled_epilogues', False)
    if value == '0' and not compiled:
        return general
    for valid, condition in ((ts.hops == 2, 'two interaction hops'),
                             (ts.pair_schedule == 'multi_hop', 'the multi_hop Z*(pair) method (multi-hop model)'),
                             (not ts.cuda_graphs, 'cuda_graphs=False')):
        if not valid:
            feature = 'compiled_epilogues' if compiled else 'ERS_T2_LAUNCHES'
            raise ValueError(feature + ' requires ' + condition)
    if compiled:
        from .compiled_strain import tile_pair as compiled_pair
        return compiled_pair
    return tile_pair


def tile_pair(q_own, x, vec, P, P_own):
    """Adapt shared_affine_raw_row_response's one dummy seed / shared second-order
    tape to ERStream's existing edge contraction. Keep the four centered VJPs
    and six (or explicitly nine) sequential library reverses. Replace scalar select-backward seeds
    with a single packed identity, and nine strided output copies with a stack.
    Symmetric U mirrors the upper triangle; no extra primal or batched backward.
    """
    from erstream.core import born
    if q_own.ndim != 1 or vec.ndim != 2 or vec.shape[1] != 3 or vec.dtype != torch.float64:
        raise ValueError('ERS_T2_LAUNCHES requires raw charge vector and FP64 (E,3) geometry')
    q = q_own.double()
    weights = torch.cat([torch.ones(1, len(q), dtype=q.dtype, device=q.device), P_own.t().to(q.dtype)])
    g = born._vjps(q, x, weights).double()
    T = g[1:].permute(1, 0, 2) - P.double()[:, :, None] * g[0][:, None, :]
    seed = torch.zeros_like(q, requires_grad=True)
    first, = torch.autograd.grad(q, vec, grad_outputs=seed, retain_graph=True, create_graph=True)
    strain = torch.einsum('ea,eb->ab', vec.detach().to(first.dtype), first)
    directions = torch.eye(9, dtype=strain.dtype, device=strain.device).reshape(9, 3, 3)
    pairs = [(a,b) for a in range(3) for b in range(3) if b >= a or not born.SYMMETRIC_U]
    rows = {(a,b): torch.autograd.grad(strain, seed, grad_outputs=directions[3*a+b],
                                     retain_graph=True)[0] for a,b in pairs}
    return T, torch.stack([rows[(min(a,b), max(a,b)) if born.SYMMETRIC_U else (a,b)]
                           for a in range(3) for b in range(3)], dim=1).reshape(-1, 3, 3).double()
