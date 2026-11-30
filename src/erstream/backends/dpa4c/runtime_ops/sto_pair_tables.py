# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Compile fixed PairFiLM and radial-mode mixing into pair-specific polynomials.

This changes floating-point evaluation order, so use only with the separately
qualified native ABI. Polynomial degree, intervals, compression stride and
derivative formulas remain unchanged. Cache entries are model-owned and guarded
by storage identity and tensor mutation versions.
"""
import hashlib
import weakref
import torch


class PairTables:
    def __init__(self):
        self.cache=weakref.WeakKeyDictionary()
        self.records=[]

    def prepare(self, descriptor, arguments):
        table,film,mixing=arguments[:3]
        signature=tuple((x.data_ptr(),x._version,tuple(x.shape),x.dtype,x.device)
                        for x in (table,film,mixing))
        previous=self.cache.get(descriptor)
        if previous is not None and previous[0]==signature:
            return (*previous[1],*arguments[3:])
        if descriptor.training or any(x.requires_grad for x in (table,film,mixing)):
            raise ValueError('Pair-table compilation requires fixed inference coefficients')
        if any(x.dtype!=torch.float32 for x in (table,film,mixing)):
            raise ValueError('Pair-table compiler requires FP32 compression artifacts')
        pairs,channels,_=film.shape
        modes=mixing.shape[2] if mixing.numel() else 0
        intervals,width=table.shape[0],channels+modes
        if table.shape[1]!=6*width or channels!=32:
            raise ValueError('Unsupported compressed table layout')
        if pairs!=arguments[3].shape[0]**2:
            raise ValueError('Pair axis does not match type embedding')
        with torch.no_grad():
            coeff=torch.cat((table[:,:4*width].reshape(intervals,width,4),
                             table[:,4*width:].reshape(intervals,width,2)),dim=-1).double()
            affine=film.double()
            composed=affine[:,None,:,0,None]*coeff[None,:,:channels,:]
            composed[:,:,:,0]+=affine[:,None,:,1]
            weights=mixing.double()
            for m in range(modes):
                composed+=weights[:,None,:,m,None]*coeff[None,:,channels+m:channels+m+1,:]
            composed=composed.float()
            packed=torch.cat((composed[...,:4].reshape(pairs,intervals,4*channels),
                              composed[...,4:].reshape(pairs,intervals,2*channels)),dim=-1)
            packed=packed.reshape(pairs*intervals,6*channels).contiguous()
            identity=torch.zeros_like(film);identity[:,:,0]=1
            absent=mixing.new_empty((pairs,channels,0))
        if not torch.isfinite(packed).all().item():
            raise ValueError('Non-finite compiled pair coefficients')
        self.cache[descriptor]=(signature,(packed,identity,absent))
        self.records.append(dict(pairs=pairs,channels=channels,modes=modes,intervals=intervals,
            base_table_bytes=table.numel()*table.element_size(),
            pair_table_bytes=packed.numel()*packed.element_size(),
            coefficient_sha256=hashlib.sha256(packed.cpu().numpy().tobytes()).hexdigest(),
            coefficient_arithmetic='FP64 composition, stored FP32; runtime polynomial remains FP32'))
        return packed,identity,absent,*arguments[3:]
