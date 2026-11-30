# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Bounded FP64 receiver-owned directed near correction prototype.

No global pair list or force atomics. CSR construction/guards use torch on the
input device. This module requires Triton only when imported; near_bins supplies
an independent CPU control. GPU execution requires separate reviewed launch.
"""
import math
import threading
_LAUNCH_LOCK = threading.Lock()   # Triton JIT/cache is not thread-safe; launches are async, so locking is cheap

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from erstream.solvers.freespace.near_bins import build_bins
from erstream.solvers.freespace.solver import ALPHA, COULOMB, check_alpha


@triton.jit
def _series(r2, alpha):
    x=alpha*alpha*r2
    y=tl.minimum(x,tl.full((),1.e-4,tl.float64))
    scale=2*alpha/libdevice.sqrt(tl.full((),3.141592653589793,tl.float64))
    value=scale*(1-y/3+y*y/10-y*y*y/42+y*y*y*y/216)
    slope=scale*alpha*alpha*(-2./3+2*y/5-y*y/7+y*y*y/27)
    return value,slope


@triton.jit
def _directed_kernel(R,Q,RECV,ORDER,OFFSETS,ATOM_BINS,PHI,FORCE,PAIRCOUNT,
                     N,SY,SZ,SX,
                     CUTOFF:tl.constexpr,BETA:tl.constexpr,
                     ALPHA_VALUE:tl.constexpr,COULOMB_VALUE:tl.constexpr,BLOCK:tl.constexpr):
    k=tl.program_id(0)
    i=tl.load(RECV+k)
    rx=tl.load(R+3*i); ry=tl.load(R+3*i+1); rz=tl.load(R+3*i+2)
    qi=tl.load(Q+i)
    cutoff=tl.full((),CUTOFF,tl.float64)
    beta=tl.full((),BETA,tl.float64)
    alpha=tl.full((),ALPHA_VALUE,tl.float64)
    coulomb=tl.full((),COULOMB_VALUE,tl.float64)
    # The exact CSR-construction bin IDs also define receiver traversal.
    # This makes guarded candidate visits identical to actual traversal visits.
    flat=tl.load(ATOM_BINS+i)
    cx=flat//(SY*SZ)
    cy=(flat//SZ)%SY
    cz=flat%SZ
    phi=tl.full((),0.,tl.float64)
    fx=tl.full((),0.,tl.float64); fy=fx; fz=fx
    pair_count=tl.full((),0,tl.int64)
    lane=tl.arange(0,BLOCK)
    for neighbor in range(27):
        x=cx+neighbor//9-1
        y=cy+(neighbor//3)%3-1
        z=cz+neighbor%3-1
        valid_bin=(x>=0)&(x<SX)&(y>=0)&(y<SY)&(z>=0)&(z<SZ)
        key=(x*SY+y)*SZ+z
        begin=tl.load(OFFSETS+key,mask=valid_bin,other=0)
        end=tl.load(OFFSETS+key+1,mask=valid_bin,other=0)
        for base in range(begin,end,BLOCK):
            slot=base+lane
            valid=slot<end
            j=tl.load(ORDER+slot,mask=valid,other=0)
            dx=rx-tl.load(R+3*j,mask=valid,other=0.)
            dy=ry-tl.load(R+3*j+1,mask=valid,other=0.)
            dz=rz-tl.load(R+3*j+2,mask=valid,other=0.)
            r2=dx*dx+dy*dy+dz*dz
            keep=valid&(j!=i)&(r2<cutoff*cutoff)
            safe=tl.maximum(r2,tl.full((),1.e-12,tl.float64))
            radius=libdevice.sqrt(safe)
            value=(libdevice.erfc(beta*radius)-libdevice.erfc(alpha*radius))/radius
            slope=(2/libdevice.sqrt(tl.full((),3.141592653589793,tl.float64))*(
                alpha*libdevice.exp(-alpha*alpha*r2)-
                beta*libdevice.exp(-beta*beta*r2))-value)/safe
            av,ad=_series(r2,alpha)
            bv,bd=_series(r2,beta)
            small=alpha*alpha*r2<tl.full((),1.e-4,tl.float64)
            value=tl.where(small,av-bv,value)
            slope=tl.where(small,ad-bd,slope)
            # C2 switch on the outer 10%; include d(switch)/dr in F.
            width=tl.full((),0.1,tl.float64)*cutoff
            start=tl.full((),0.9,tl.float64)*cutoff
            t=tl.minimum(tl.maximum((radius-start)/width,0.),1.)
            tail=1.-t
            switch=tail*tail*tail*(1.+3.*t+6.*t*t)
            dswitch=-30.*t*t*tail*tail/width
            slope=slope*switch+value*dswitch/radius
            value=value*switch
            qj=tl.load(Q+j,mask=keep,other=0.)
            value=tl.where(keep,value,0.)
            slope=tl.where(keep,slope,0.)
            phi+=tl.sum(coulomb*qj*value,0)
            factor=-coulomb*qi*qj*slope
            fx+=tl.sum(factor*dx,0)
            fy+=tl.sum(factor*dy,0)
            fz+=tl.sum(factor*dz,0)
            pair_count+=tl.sum(keep.to(tl.int64),0)
    tl.store(PHI+k,phi)
    tl.store(FORCE+3*k,fx); tl.store(FORCE+3*k+1,fy); tl.store(FORCE+3*k+2,fz)
    tl.store(PAIRCOUNT+k,pair_count)


@torch.no_grad()
def near_cuda(positions,charges,cutoff,beta,*,block=128,capture_assembly=False,receivers=None,alpha=ALPHA,**guards):
    """Return E/phi/F/stats after guarded single-graph CSR construction.

    FP64 libdevice erfc/exp/sqrt dispatch was inspected in installed Triton3.6.0:
    it maps to __nv_erfc/__nv_exp/__nv_sqrt. FMA fusion is disabled. Actual GPU
    numerical parity and performance remain separate measured gates.
    """
    alpha = check_alpha(alpha)
    if positions.device.type!='cuda' or charges.device!=positions.device:
        raise ValueError('Matching CUDA tensors required')
    if charges.dtype!=torch.float64 or charges.shape!=(len(positions),):
        raise ValueError('Matching FP64 charge vector required')
    if not bool(torch.isfinite(charges).all()) or not math.isfinite(beta) or not 0<beta<alpha:
        raise ValueError('Finite charges and 0 < beta < alpha required')
    if block not in (32,64,128,256):
        raise ValueError('Bounded block size must be 32,64,128 or256')
    # Contiguity copies are O(N), never pair-sized. Inputs remain unchanged.
    r,q=positions.contiguous(),charges.contiguous()
    bins=build_bins(r,cutoff,**guards)
    recv=torch.arange(len(q),device=q.device) if receivers is None else receivers.to(q.device).contiguous()
    phi=torch.empty(len(recv),dtype=q.dtype,device=q.device); force=torch.empty(len(recv),3,dtype=r.dtype,device=r.device)
    directed_counts=torch.empty(len(recv),dtype=torch.int64,device=q.device)
    with torch.cuda.device(r.device), _LAUNCH_LOCK:
        compiled=_directed_kernel[(len(recv),)](r,q,recv,bins.order,bins.offsets,bins.atom_bins,phi,force,directed_counts,
            len(q),bins.shape[1],bins.shape[2],bins.shape[0],
            float(cutoff),float(beta),alpha,COULOMB,block,enable_fp_fusion=False,num_warps=4)
    energy=.5*torch.dot(q[recv],phi)
    directed_pairs=int(directed_counts.sum())
    assembly={}
    if capture_assembly:
        assembly={"kernel_ptx":compiled.asm["ptx"],"kernel_llvm":compiled.asm["llir"]}
    return energy,phi,force,dict(**assembly,**bins.stats,directed_pairs=directed_pairs,
        backend='Triton FP64 receiver-owned directed near',fma_enabled=False,
        block=block,libdevice='FP64 __nv_erfc/__nv_exp/__nv_sqrt',
        qualification='prototype; GPU numerical/performance gates required')
