# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""First-gradient inference lowering for masked FP64 charge projection.

Inputs/mask are read-only. Only block partials, scalar reductions and required
charge/gradient outputs are owned; no N-element FP64 mask/weighted copy.
"""
from contextlib import contextmanager
import torch
from torch.autograd.function import once_differentiable
import triton as tr
import triton.language as tl


@tr.jit
def _reduce(X,M,P,N:tl.constexpr,HAS_MASK:tl.constexpr,BLOCK:tl.constexpr):
    ids=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);valid=ids<N
    x=tl.load(X+ids,valid,0)
    if HAS_MASK:w=tl.load(M+ids,valid,False).to(tl.float64)
    else:w=valid.to(tl.float64)
    tl.store(P+tl.program_id(0)*2,tl.sum(x*w,0))
    tl.store(P+tl.program_id(0)*2+1,tl.sum(w,0))


@tr.jit
def _shift(X,M,S,T,O,N:tl.constexpr,HAS_MASK:tl.constexpr,BACKWARD:tl.constexpr,BLOCK:tl.constexpr):
    ids=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);valid=ids<N
    total=tl.load(S);count=tl.load(S+1);target=tl.load(T)
    delta=tl.where(count>0,((-total) if BACKWARD else (target-total))/tl.maximum(count,1.),0.)
    x=tl.load(X+ids,valid,0)
    if HAS_MASK:w=tl.load(M+ids,valid,False).to(tl.float64)
    else:w=valid.to(tl.float64)
    tl.store(O+ids,(x+delta)*w,valid)


def apply_projection(raw,mask,target,backward=False):
    n=raw.numel();block=512
    partial=torch.empty((tr.cdiv(n,block),2),dtype=torch.float64,device=raw.device)
    if n:_reduce[(len(partial),)](raw,mask,partial,n,mask.numel()>0,block,num_warps=4,enable_fp_fusion=False)
    sums=partial.sum(0);out=torch.empty_like(raw)
    if n:_shift[(tr.cdiv(n,block),)](raw,mask,sums,target,out,n,mask.numel()>0,backward,block,num_warps=4,enable_fp_fusion=False)
    return out


class Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx,raw,mask,target):
        ctx.save_for_backward(mask,target)
        return apply_projection(raw,mask,target)
    @staticmethod
    @once_differentiable
    def backward(ctx,gradient):
        mask,target=ctx.saved_tensors
        return apply_projection(gradient.contiguous(),mask,target,True),None,None


def eligible(raw,target,mask):
    return (isinstance(raw,torch.Tensor) and raw.device.type=='cuda' and raw.dtype==torch.float64
        and raw.ndim==2 and raw.shape[0]==1 and raw.is_contiguous()
        and (mask is None or (isinstance(mask,torch.Tensor) and mask.device==raw.device and
            mask.dtype==torch.bool and mask.shape==raw.shape and mask.is_contiguous()))
        and (not isinstance(target,torch.Tensor) or (target.device==raw.device and target.numel()==1
            and not target.requires_grad and target.dtype==torch.float64)))


@contextmanager
def bounded_charge_projection():
    from deepmd_lr.nvalchemi import driver
    from erstream.backends.dpa4c.runtime_ops import sto_inference_executor as executor
    original=driver.project_to_total_charge
    record=dict(calls=0,fallback_calls=0,contract='active inference executor; FP64 contiguous batch-one; Boolean mask; first gradient only')
    def project(raw,total_charge=0.,mask=None):
        if executor.ACTIVE.get() is None or not eligible(raw,total_charge,mask):
            record['fallback_calls']+=1
            return original(raw,total_charge,mask=mask)
        record['calls']+=1
        target=torch.as_tensor(total_charge,dtype=raw.dtype,device=raw.device).reshape(1).contiguous()
        if mask is None:mask=torch.empty(0,dtype=torch.bool,device=raw.device)
        return Projection.apply(raw,mask,target)
    driver.project_to_total_charge=project
    try:yield record
    finally:driver.project_to_total_charge=original
