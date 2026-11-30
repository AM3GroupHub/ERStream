# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Inference-only convolution/virial fusion consuming compiler-owned spectrum."""
import ast
from contextlib import contextmanager
import hashlib

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _fused(R,I,K2,KV,BX,BY,BZ,Alpha,Volume,Out,
           NX:tl.constexpr,NY:tl.constexpr,NZH:tl.constexpr,NZ:tl.constexpr,BLOCK:tl.constexpr):
    ids=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);valid=ids<NX*NY*NZH
    iz=ids%NZH;iy=(ids//NZH)%NY;ix=ids//(NZH*NY)
    ar=tl.load(R+ids*2,valid,0);ai=tl.load(I+ids*2,valid,0)
    ks=tl.load(K2+ids,valid,0);alpha=tl.load(Alpha);volume=tl.load(Volume)
    sf=tl.load(BX+ix,valid,1)*tl.load(BY+iy,valid,1)*tl.load(BZ+iz,valid,1)
    threshold=tl.full((),1e-10,tl.float64);sf=tl.maximum(sf,threshold);sf_sq=sf*sf
    prefactor=1./(4.*alpha*alpha)
    denominator=tl.where(ks>=threshold,ks,1.)
    exp_factor=libdevice.exp(-prefactor*ks)/denominator
    twopi=tl.full((),6.283185307179586,tl.float64)
    factor=twopi*exp_factor/(volume*sf_sq)
    factor=tl.where(valid & (ks>=threshold) & (ids!=0),factor,0.)
    br=ar*factor;bi=ai*factor
    weight=tl.where((iz==0)|((NZ%2==0)&(iz==NZH-1)),1.,2.).to(tl.float64)
    energy=weight*(ar*br+ai*bi);energy=tl.where(valid & (ks>threshold),energy,0.)
    ef=energy*(2.*(1.+ks*(0.25/(alpha*alpha)))/tl.maximum(ks,tl.full((),1e-30,tl.float64)))
    x=tl.load(KV+ids*3,valid,0);y=tl.load(KV+ids*3+1,valid,0);z=tl.load(KV+ids*3+2,valid,0)
    row=tl.program_id(0)*7
    tl.store(Out+row,tl.sum(energy,0));tl.store(Out+row+1,tl.sum(x*x*ef,0))
    tl.store(Out+row+2,tl.sum(y*y*ef,0));tl.store(Out+row+3,tl.sum(z*z*ef,0))
    tl.store(Out+row+4,tl.sum(x*y*ef,0));tl.store(Out+row+5,tl.sum(x*z*ef,0));tl.store(Out+row+6,tl.sum(y*z*ef,0))
    # Every frequency has a unique writer. Raw values needed by the virial
    # are already held in registers before these stores.
    tl.store(R+ids*2,br,valid);tl.store(I+ids*2,bi,valid)


def consume_spectrum(mesh_fft,k_squared,moduli_x,moduli_y,moduli_z,alpha,volume,k_vectors,mesh_dimensions):
    if torch.is_grad_enabled() or mesh_fft.dtype!=torch.complex128 or mesh_fft.device.type!='cuda' or not mesh_fft.is_contiguous() or mesh_fft.is_conj():
        raise RuntimeError('unqualified spectrum ownership/precision')
    nx,ny,nz=mesh_dimensions;nc=nz//2+1;n=nx*ny*nc
    if mesh_fft.numel()!=n or mesh_fft.ndim not in (3,4) or (mesh_fft.ndim==4 and mesh_fft.shape[0]!=1):
        raise RuntimeError('single-system spectrum required')
    tensors=(k_squared,k_vectors,moduli_x,moduli_y,moduli_z,alpha,volume)
    if any(t.dtype!=torch.float64 or t.device!=mesh_fft.device or not t.is_contiguous() for t in tensors):
        raise RuntimeError('unqualified spectrum parameter layout')
    if k_squared.numel()!=n or k_vectors.numel()!=n*3 or [t.numel() for t in (moduli_x,moduli_y,moduli_z)]!=[nx,ny,nc] or alpha.numel()!=1 or volume.numel()!=1:
        raise RuntimeError('spectrum parameter shapes changed')
    partial=torch.empty((triton.cdiv(n,256),7),device=mesh_fft.device,dtype=torch.float64)
    _fused[(len(partial),)](mesh_fft.real,mesh_fft.imag,k_squared,k_vectors,moduli_x,moduli_y,moduli_z,alpha,volume,partial,
        nx,ny,nc,nz,256,num_warps=4,enable_fp_fusion=False)
    trace,xx,yy,zz,xy,xz,yz=partial.sum(0).unbind()
    virial=torch.stack((trace-xx,-xy,-xz,-xy,trace-yy,-yz,-xz,-yz,trace-zz)).reshape(1,3,3)
    return mesh_fft,virial


def lower_source(source):
    from erstream.backends.dpa4c.runtime_ops.dpa4clr_donated_fft import prove_last_use
    proof=prove_last_use(source);tree=ast.parse(source);body=tree.body[0].body
    index=next(i for i,n in enumerate(body) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='convolved_mesh')
    producer=body[index]
    expected='torch.ops.nvalchemiops.pme_fused_convolve(mesh_fft, k_squared, moduli_x, moduli_y, moduli_z, alpha_gsf, volume, is_batch, is_compiled)'
    if ast.unparse(producer.value)!=expected:raise ValueError('convolution inputs changed')
    if ast.unparse(body[index+1])!='virial = None':raise ValueError('virial initialization changed')
    block=body[index+2]
    if not isinstance(block,ast.If) or ast.unparse(block.test)!='compute_virial':raise ValueError('virial control changed')
    for call in (n for n in ast.walk(block) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)):
        expected_kw=dict(mesh_fft_raw='mesh_fft_raw',convolved_mesh='convolved_mesh',k_vectors='k_vectors',k_squared='k_squared',alpha='alpha',mesh_dimensions='mesh_dimensions',is_batch='is_batch',device='device',dtype='input_dtype')
        actual={k.arg:ast.unparse(k.value).removesuffix('.detach()') for k in call.keywords}
        if actual!=expected_kw:raise ValueError('virial readers changed')
    replacement=ast.parse('convolved_mesh, virial = fused_convolve_virial(mesh_fft, k_squared, moduli_x, moduli_y, moduli_z, alpha_gsf, volume, k_vectors, mesh_dimensions)').body[0]
    body[index:index+3]=[replacement];ast.fix_missing_locations(tree)
    return ast.unparse(tree)+'\n',dict(proof,producer='owned forward spectrum consumed after per-frequency virial reads',
        raw_alias_release='after fused convolution/virial; before donated inverse')


@contextmanager
def fused_pme_spectrum():
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_donated_fft as donation
    from erstream.backends.dpa4c.runtime_ops import sto_pme_plan as planner
    original_factory=donation.donated_pme_fft
    record=dict(programs=[],calls=0,full_convolved_allocations=0,donated_bytes=0)
    def consume(*args):
        result=consume_spectrum(*args);record['calls']+=1;record['donated_bytes']+=args[0].numel()*16
        return result
    @contextmanager
    def factory(*args,**kwargs):
        with original_factory(*args,**kwargs) as existing:
            previous=planner.lower_lifetimes
            def lower(function,output):
                compiled,provenance=previous(function,output)
                path=output.with_name('pme_bounded_fft.py');lowered,proof=lower_source(path.read_text())
                generated=output.with_name('pme_fused_spectrum.py');generated.write_text(lowered)
                namespace=dict(compiled.__globals__,fused_convolve_virial=consume)
                exec(compile(lowered,str(generated),'exec'),namespace)
                proof.update(source=str(generated),lowered_sha256=hashlib.sha256(lowered.encode()).hexdigest())
                record['programs'].append(proof)
                existing['programs'][-1]['superseded_producer']='fresh convolution output replaced by owned forward spectrum after fused virial reads'
                provenance.update(fused_spectrum=proof)
                return namespace[function.__name__],provenance
            planner.lower_lifetimes=lower
            try:yield existing
            finally:planner.lower_lifetimes=previous
    donation.donated_pme_fft=factory
    try:yield record
    finally:donation.donated_pme_fft=original_factory
