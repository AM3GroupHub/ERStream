# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Inference-only FP64 cell-gradient reduction without an N x 9 outer owner."""
from contextlib import contextmanager
import hashlib
import inspect
import torch
import triton
import triton.language as tl


@triton.jit
def _outer_partials(P,G,O,N:tl.constexpr,BLOCK:tl.constexpr):
    ids=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    valid=ids<N
    for i in tl.static_range(3):
        p=tl.load(P+ids*3+i,valid,0)
        for j in tl.static_range(3):
            g=tl.load(G+ids*3+j,valid,0)
            tl.store(O+tl.program_id(0)*9+i*3+j,tl.sum(p*g,0))


def position_force_sum(positions,gradient):
    n=len(positions);block=256
    partial=torch.empty((triton.cdiv(n,block),9),device=positions.device,dtype=torch.float64)
    if n:
        _outer_partials[(len(partial),)](positions,gradient,partial,n,block,num_warps=4,enable_fp_fusion=False)
    return partial.sum(0).reshape(1,3,3)


@contextmanager
def bounded_cell_gradient(*, require_planned=False):
    from nvalchemiops.torch.interactions.electrostatics import pme
    original=pme._pme_cell_grad_from_virial
    reference_impl=pme._pme_reciprocal_space_impl
    source=inspect.getsource(original)
    record=dict(calls=0,fallback_calls=0,source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        contract='FP64 batch-one contiguous CUDA first-gradient inference; unchanged solve and cell inverse',
        partial_bytes_per_256_atoms=72,require_planned=require_planned)
    def evaluate(positions,dEdR,cell,virial,batch_idx,cell_inv_t=None):
        supported=(not torch.is_grad_enabled() and positions.device.type=='cuda'
            and (not require_planned or pme._pme_reciprocal_space_impl is not reference_impl)
            and positions.dtype==dEdR.dtype==cell.dtype==virial.dtype==torch.float64
            and positions.ndim==2 and positions.shape==dEdR.shape and positions.shape[1]==3
            and positions.is_contiguous() and dEdR.is_contiguous() and cell.numel()==virial.numel()==9
            and positions.device==dEdR.device==cell.device==virial.device)
        if not supported:
            record['fallback_calls']+=1
            return original(positions,dEdR,cell,virial,batch_idx,cell_inv_t)
        record['calls']+=1
        pos_term=position_force_sum(positions,dEdR)
        target=-virial.to(torch.float64)-pos_term
        if cell_inv_t is not None:
            inv_t_3d=pme._normalize_cell_inv_t_cache(cell_inv_t).to(torch.float64)
            return torch.matmul(inv_t_3d,target).to(cell.dtype)
        cell_3d=cell if cell.dim()==3 else cell.unsqueeze(0)
        return torch.linalg.solve(cell_3d.transpose(-1,-2).to(torch.float64),target).to(cell.dtype)
    pme._pme_cell_grad_from_virial=evaluate
    try:yield record
    finally:pme._pme_cell_grad_from_virial=original
