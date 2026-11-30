# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Consume FP64 complex spectrum as a pitched real grid and gather without copy."""
import ast
from contextlib import contextmanager
import ctypes
import hashlib
import inspect
from ..compat.toolkit_ops import producer_source
import weakref

import torch
from erstream.backends.dpa4c.runtime_ops.dpa4clr_padded_fft import Plans


class InversePlans(Plans):
    def __init__(self,record):
        super().__init__(record)
        self.library.cufftExecZ2D.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p]
    def execute(self,spectrum,nz,batch):
        key=(str(spectrum.device),nz,batch)
        if key not in self.entries:
            if len(self.entries)>=4:raise RuntimeError('bounded inverse plan budget exceeded')
            handle=ctypes.c_int();self.check('cufftCreate',ctypes.byref(handle))
            try:
                self.check('cufftSetAutoAllocation',handle,0)
                n=ctypes.c_int(nz);ie=ctypes.c_int(nz//2+1);oe=ctypes.c_int(2*ie.value);size=ctypes.c_size_t()
                self.check('cufftMakePlanMany',handle,1,ctypes.byref(n),ctypes.byref(ie),1,ie.value,
                    ctypes.byref(oe),1,oe.value,0x6c,batch,ctypes.byref(size))
                workspace=torch.empty(size.value,dtype=torch.uint8,device=spectrum.device)
                self.check('cufftSetWorkArea',handle,workspace.data_ptr())
            except BaseException:
                self.library.cufftDestroy(handle);raise
            self.entries[key]=(handle,workspace)
            self.record['plans'].append(dict(device=str(spectrum.device),nz=nz,batch=batch,workspace_bytes=size.value))
        handle,workspace=self.entries[key];stream=torch.cuda.current_stream(spectrum.device)
        self.check('cufftSetStream',handle,stream.cuda_stream)
        self.check('cufftExecZ2D',handle,spectrum.data_ptr(),spectrum.data_ptr())
        spectrum.record_stream(stream);workspace.record_stream(stream)


def inverse(value,s,norm='forward',dim=(-3,-2,-1),*,plans,plane_tile=8):
    shape=tuple(value.shape[-3:]);nx,ny,nz=s;nc=nz//2+1
    if (torch.is_grad_enabled() or value.device.type!='cuda' or value.dtype!=torch.complex128
            or not value.is_contiguous() or value.is_conj() or value.ndim not in (3,4)
            or (value.ndim==4 and value.shape[0]!=1) or shape!=(nx,ny,nc)
            or tuple(d%value.ndim for d in dim)!=tuple(range(value.ndim-3,value.ndim))
            or norm!='forward' or plane_tile!=8 or torch.cuda.is_current_stream_capturing()):
        raise RuntimeError('unqualified owned inverse spectrum/layout/normalization')
    spectrum=value[0] if value.ndim==4 else value
    for begin in range(0,nc,plane_tile):
        region=spectrum[:,:,begin:begin+plane_tile]
        region.copy_(torch.fft.ifft(region,dim=0,norm=norm))
    for begin in range(0,nx,plane_tile):
        region=spectrum[begin:begin+plane_tile]
        region.copy_(torch.fft.ifft(region,dim=1,norm=norm))
    for begin in range(0,nx,plane_tile):
        region=spectrum[begin:begin+plane_tile]
        plans.execute(region,nz,len(region)*ny)
    parent=torch.view_as_real(spectrum).reshape(nx,ny,2*nc)
    real=parent[:,:,:nz]
    return real.unsqueeze(0) if value.ndim==4 else real


def lower_gather(source):
    tree=ast.parse(source);changed=[]
    class Mesh(ast.NodeTransformer):
        def visit_Call(self,node):
            self.generic_visit(node)
            if isinstance(node.func,ast.Attribute) and node.func.attr=='contiguous' and isinstance(node.func.value,ast.Call) and ast.unparse(node.func.value.func)=='mesh.to':
                if node.args or node.keywords or ast.unparse(node.func.value)!='mesh.to(input_dtype)':raise ValueError('gather cast/layout changed')
                changed.append(node);return ast.Name(id='mesh',ctx=ast.Load())
            return node
    tree=Mesh().visit(tree)
    if len(changed)!=1:raise ValueError('gather mesh final reader changed')
    ast.fix_missing_locations(tree);return ast.unparse(tree)+'\n'


def lower_source(source):
    tree=ast.parse(source);body=tree.body[0].body
    producer=[(i,n) for i,n in enumerate(body) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='potential_mesh']
    if len(producer)!=1:raise ValueError('ambiguous real-grid ownership')
    index,node=producer[0]
    expected="bounded_inverse(convolved_mesh, norm='forward', s=mesh_dimensions, dim=fft_dims).to(input_dtype)"
    if ast.unparse(node.value)!=expected or ast.unparse(body[index+1])!='del convolved_mesh':raise ValueError('inverse final spectrum consumer changed')
    readers=body[index+2]
    if not isinstance(readers,ast.If) or ast.unparse(readers.test)!='compute_forces':raise ValueError('real-grid gather schedule changed')
    first=readers.body[0]
    if ast.unparse(first)!="raw_energies, gathered_force = spline_gather_with_force(pos_spline, chg_spline, potential_mesh, cell_spline, spline_order=spline_order, batch_idx=batch_idx, cell_inv_t=cell_inv_t)":
        raise ValueError('real-grid gather inputs changed')
    if ast.unparse(body[index+3])!='del potential_mesh':raise ValueError('real-grid release changed')
    # The existing fallback/cache branches are preserved, but this owned
    # schedule is restricted to explicit forces and one no-grad system.
    node.value.func.value.func.id='arena_inverse'
    first.value.func.id='arena_gather'
    ast.fix_missing_locations(tree);lowered=ast.unparse(tree)+'\n'
    return lowered,dict(source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        contract='owned spectrum consumed by inverse; pitched real alias consumed by force gather; release after gather; single current stream')


@contextmanager
def inverse_pme_arena():
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_fused_spectrum as fusion
    from erstream.backends.dpa4c.runtime_ops import sto_pme_plan as planner
    from nvalchemiops.torch import spline
    original=fusion.fused_pme_spectrum
    record=dict(programs=[],plans=[],inverse_calls=0,gather_calls=0,full_real_allocations=0,contiguous_mesh_copies=0)
    plans=InversePlans(record);owned={};launches={}
    for batch,name in [(False,'_gather_with_force_forward_launch'),(True,'_batch_gather_with_force_forward_launch')]:
        function=getattr(spline,name);source,_profile=producer_source(function,name);lowered=lower_gather(source)
        namespace=dict(inspect.unwrap(function).__globals__);exec(compile(lowered,'<owned-pitched-gather>','exec'),namespace)
        launches[batch]=namespace[name]
        record.setdefault('gather_sources',[]).append(dict(name=name,source_sha256=hashlib.sha256(source.encode()).hexdigest(),lowered_sha256=hashlib.sha256(lowered.encode()).hexdigest()))
    def consume(*args,**kwargs):
        mesh=inverse(*args,**kwargs,plans=plans);owned[mesh.data_ptr()]=weakref.ref(mesh)
        record['inverse_calls']+=1;return mesh
    def gather(positions,charges,mesh,cell,spline_order=4,batch_idx=None,cell_inv_t=None):
        reference=owned.pop(mesh.data_ptr(),None)
        if reference is None or reference() is not mesh or torch.is_grad_enabled() or mesh.dtype!=torch.float64 or positions.dtype!=torch.float64 or cell_inv_t is None or spline_order not in (2,3,4,5,6):
            raise RuntimeError('unqualified pitched-grid gather ownership')
        if batch_idx is None:
            if mesh.ndim!=3:raise RuntimeError('single-system gather requires rank three')
            result=launches[False](positions,charges,mesh,cell_inv_t,spline_order)
        else:
            if mesh.ndim!=4 or mesh.shape[0]!=1:raise RuntimeError('batch-one pitched gather required')
            result=launches[True](positions,charges,mesh,batch_idx,cell_inv_t,spline_order)
        record['gather_calls']+=1;return result
    @contextmanager
    def factory():
        from erstream.backends.dpa4c.runtime_ops import dpa4clr_donated_fft as donation
        with original() as parent:
            previous_factory=donation.donated_pme_fft
            @contextmanager
            def owned_factory(*args,**kwargs):
                with previous_factory(*args,**kwargs) as existing:
                    previous=planner.lower_lifetimes
                    def lower(function,output):
                        compiled,provenance=previous(function,output)
                        path=output.with_name('pme_fused_spectrum.py');lowered,proof=lower_source(path.read_text())
                        generated=output.with_name('pme_inverse_arena.py');generated.write_text(lowered)
                        namespace=dict(compiled.__globals__,arena_inverse=consume,arena_gather=gather)
                        exec(compile(lowered,str(generated),'exec'),namespace)
                        proof.update(source=str(generated),lowered_sha256=hashlib.sha256(lowered.encode()).hexdigest());record['programs'].append(proof)
                        provenance['inverse_arena']=proof
                        return namespace[function.__name__],provenance
                    planner.lower_lifetimes=lower
                    try:yield existing
                    finally:planner.lower_lifetimes=previous
            donation.donated_pme_fft=owned_factory
            try:yield parent
            finally:donation.donated_pme_fft=previous_factory
    fusion.fused_pme_spectrum=factory
    try:yield record
    finally:
        fusion.fused_pme_spectrum=original;plans.close();owned.clear()
