# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Capacity-only reciprocal metadata regeneration across the global PME phase."""
from contextlib import contextmanager
import hashlib
import inspect
import math
import torch


def bounded_vectors(term, cell, planes=8):
    """Same native frequencies/formula, with bounded Miller/product temporaries."""
    from deepmd_lr.cell import inverse_3x3
    if cell.requires_grad or planes < 1:raise ValueError('detached inference cell required')
    nx,ny,nz=map(int,term._mesh(cell));nc=nz//2+1
    options=dict(device=cell.device,dtype=cell.dtype)
    kx=torch.fft.fftfreq(nx,d=1.,**options)*nx
    ky=torch.fft.fftfreq(ny,d=1.,**options)*ny
    kz=torch.fft.rfftfreq(nz,d=1.,**options)*nz
    reciprocal=2.*math.pi*inverse_3x3(cell.reshape(3,3))
    vectors=torch.empty((nx,ny,nc,3),**options);squares=torch.empty((nx,ny,nc),**options)
    for begin in range(0,nx,planes):
        end=min(begin+planes,nx)
        grid=torch.stack(torch.meshgrid(kx[begin:end],ky,kz,indexing='ij'),dim=-1)
        value=grid@reciprocal.transpose(0,1)
        vectors[begin:end].copy_(value)
        squares[begin:end].copy_((value*value).sum(-1).clamp(min=1e-12))
        del grid,value
    return vectors,squares


@contextmanager
def reciprocal_phase(term):
    """Exclusive inference; no previous-cache references retained by this owner."""
    from deepmd_lr.nvalchemi import driver
    from erstream.backends.dpa4c.runtime_ops.dpa4clr_miller_liveness import audit_module,lower_source
    import textwrap
    audit_module(inspect.getsource(inspect.getmodule(type(term))))
    lower_source(textwrap.dedent(inspect.getsource(type(term)._k_vectors_for)))
    original=driver._long_range_global
    signature=inspect.getclosurevars(original).nonlocals.get('signature',inspect.signature(original))
    if 'coord' not in signature.parameters or 'term' not in signature.parameters:raise ValueError('unknown LR call signature')
    record=dict(calls=0,regenerations=0,retired_bytes=0,retired_entries=0,source_sha256=hashlib.sha256(inspect.getsource(original).encode()).hexdigest(),
        contract='Exclusive fixed inference; native reciprocal formula regenerated in 8-plane blocks before global PME, cache retired after completed global autograd; native optional cache remains empty on exit')
    def evaluate(*args,**kwargs):
        bound=signature.bind(*args,**kwargs);bound.apply_defaults();v=bound.arguments
        if v['term'] is not term:raise ValueError('unexpected reciprocal metadata owner')
        if term.method!='pme' or not v['compute_virial']:raise ValueError('full PME/virial inference required')
        if term._k_cache is None:
            cell=torch.as_tensor(v['cell'],device=v['device'],dtype=v['dtype']).detach().reshape(1,3,3)
            with torch.no_grad():term._k_cache=bounded_vectors(term,cell)
            record['regenerations']+=1
        result=original(*args,**kwargs)
        cache=term._k_cache
        pointers={t.untyped_storage().data_ptr() for t in cache}
        if any(isinstance(t,torch.Tensor) and t.untyped_storage().data_ptr() in pointers for t in result.values()):
            raise RuntimeError('published output aliases reciprocal metadata')
        record['retired_bytes']+=sum(t.numel()*t.element_size() for t in cache);record['retired_entries']+=1
        term._k_cache=None
        record['calls']+=1
        return result
    driver._long_range_global=evaluate
    try:yield record
    finally:driver._long_range_global=original
