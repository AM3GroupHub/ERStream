# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Guarded last-use donation of PME convolution storage to bounded inverse FFT.

Only the restricted inference schedule may consume this buffer. Public FFT
helpers retain read-only ownership and native fallback semantics.
"""
import ast
from contextlib import contextmanager
import hashlib
import inspect
import textwrap

import torch
from erstream.backends.dpa4c.runtime_ops.dpa4clr_bounded_fft import eligible, irfftn


def consume_inverse(value, s, norm='forward', dim=(-3, -2, -1), *, plane_tile=8):
    """Consume compiler-owned spectrum; caller must have proved its last use."""
    if plane_tile < 1:
        raise ValueError('FFT plane tile must be positive')
    if (not eligible(value, dim, torch.complex128) or not value.is_contiguous()
            or value.is_conj() or len(s)!=3 or tuple(value.shape[-3:-1])!=tuple(s[:2])
            or value.shape[-1]!=s[-1]//2+1):
        return irfftn(value, s=s, norm=norm, dim=dim, plane_tile=plane_tile)
    spectrum=value[0] if value.ndim==4 else value
    nx,ny,nz=s
    for begin in range(0,spectrum.shape[2],plane_tile):
        region=spectrum[:,:,begin:begin+plane_tile]
        region.copy_(torch.fft.ifft(region,dim=0,norm=norm))
    for begin in range(0,nx,plane_tile):
        region=spectrum[begin:begin+plane_tile]
        region.copy_(torch.fft.ifft(region,dim=1,norm=norm))
    real=torch.empty((nx,ny,nz),dtype=torch.float64,device=value.device)
    for begin in range(0,nx,plane_tile):
        real[begin:begin+plane_tile].copy_(torch.fft.irfft(spectrum[begin:begin+plane_tile],n=nz,dim=2,norm=norm))
    return real.unsqueeze(0) if value.ndim==4 else real


def prove_last_use(source):
    tree=ast.parse(source); body=tree.body[0].body
    producer=[(i,n) for i,n in enumerate(body) if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='convolved_mesh' for t in n.targets)]
    inverse=[(i,n) for i,n in enumerate(body) if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='potential_mesh' for t in n.targets)]
    if len(producer)!=1 or len(inverse)!=1: raise ValueError('ambiguous PME buffer ownership')
    pi,p=producer[0]; ii,n=inverse[0]
    if ast.unparse(p.value.func)!='torch.ops.nvalchemiops.pme_fused_convolve':
        raise ValueError('unknown spectrum producer')
    calls=[c for c in ast.walk(n) if isinstance(c,ast.Call) and isinstance(c.func,ast.Name) and c.func.id=='bounded_inverse']
    if len(calls)!=1 or ast.unparse(calls[0].args[0])!='convolved_mesh' or pi>=ii:
        raise ValueError('unknown inverse consumer')
    if ast.unparse(body[ii+1])!='del convolved_mesh': raise ValueError('missing immediate release')
    if any(isinstance(c,ast.Name) and c.id=='convolved_mesh' and isinstance(c.ctx,ast.Load)
           for statement in body[ii+1:] for c in ast.walk(statement)):
        raise ValueError('spectrum has a subsequent reader')
    between=body[pi+1:ii]
    # Only virial initialization/reduction and FFT input release are admitted;
    # no aliases may escape via assignments or unknown calls.
    expected=['virial = None', 'if compute_virial:', 'del mesh_fft_raw, mesh_fft']
    if len(between)!=3 or any(not ast.unparse(n).startswith(prefix) for n,prefix in zip(between,expected)):
        raise ValueError('unknown spectrum lifetime schedule')
    virial=between[1]
    assignments=[c for c in ast.walk(virial) if isinstance(c,(ast.Assign,ast.AnnAssign,ast.AugAssign))]
    if len(assignments)!=2 or any(not isinstance(c,ast.Assign) or len(c.targets)!=1
            or ast.unparse(c.targets[0])!='virial' or not isinstance(c.value,ast.Call)
            or ast.unparse(c.value.func)!='_compute_pme_reciprocal_virial' for c in assignments):
        raise ValueError('virial block may escape spectrum aliases')
    if any(isinstance(c,(ast.Return,ast.Yield,ast.YieldFrom,ast.Expr)) for c in ast.walk(virial)):
        raise ValueError('virial block has unknown effects')
    readers=[c for c in ast.walk(virial) if isinstance(c,ast.Call) and isinstance(c.func,ast.Name)]
    if len(readers)!=2 or any(c.func.id!='_compute_pme_reciprocal_virial' for c in readers):
        raise ValueError('unknown virial reader')
    return dict(producer='fresh PME convolution output',last_reader='bounded inverse FFT',
        release='immediately after inverse',stream='current; ordered after spectral virial',
        source_sha256=hashlib.sha256(source.encode()).hexdigest())


@contextmanager
def donated_pme_fft(plane_tile=8, *, bounded_record=None):
    """Wrap existing bounded lowering without changing historical source hashes."""
    from erstream.backends.dpa4c.runtime_ops import sto_pme_plan as planner
    original=planner.lower_lifetimes
    record=dict(programs=[],calls=0,donated_calls=0,fallback_calls=0)
    def consume(*args,**kwargs):
        record['calls']+=1
        if bounded_record is not None: bounded_record['inverse_calls']+=1
        value=args[0]
        if eligible(value,kwargs.get('dim',(-3,-2,-1)),torch.complex128) and value.is_contiguous() and not value.is_conj():
            record['donated_calls']+=1
        else: record['fallback_calls']+=1
        return consume_inverse(*args,**kwargs,plane_tile=plane_tile)
    def lower(function,output):
        compiled,provenance=original(function,output)
        generated=output.with_name('pme_bounded_fft.py')
        proof=prove_last_use(generated.read_text())
        # The convolution implementation allocates its output independently.
        from nvalchemiops.torch.interactions.electrostatics import pme
        producer=textwrap.dedent(inspect.getsource(pme._pme_convolve_forward))
        assert 'convolved_real = torch.empty_like(mesh_fft_real)' in producer
        assert 'torch.view_as_complex(convolved_real)' in producer
        producer_path=output.with_name('donated_convolution_producer.py');producer_path.write_text(producer)
        proof.update(producer_source=str(producer_path),producer_sha256=hashlib.sha256(producer.encode()).hexdigest())
        compiled.__globals__['bounded_inverse']=consume
        record['programs'].append(proof)
        provenance['inverse_spectrum_ownership']='donated after final spectral virial read'
        return compiled,provenance
    planner.lower_lifetimes=lower
    try: yield record
    finally: planner.lower_lifetimes=original
