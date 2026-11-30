# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Compiler-owned padded spread storage donated to FP64 forward FFT.

Single-system inference only. Public FFT and spread calls retain read-only
semantics. cuFFT plans have explicit Torch-owned bounded workspaces.
"""
import ast
from contextlib import contextmanager
import ctypes
import hashlib
import inspect
from ..compat.toolkit_ops import producer_source


def prove_mesh_last_use(source):
    body=ast.parse(source).body[0].body
    producers=[(i,n) for i,n in enumerate(body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='mesh_grid' for t in n.targets)]
    readers=[(i,n) for i,n in enumerate(body) if any(isinstance(c,ast.Name) and c.id=='mesh_grid' and isinstance(c.ctx,ast.Load) for c in ast.walk(n))]
    if len(producers)!=1 or len(readers)!=1:raise ValueError('PME mesh aliases or readers changed')
    pi,p=producers[0];ri,r=readers[0]
    if ast.unparse(p.value.func)!='spline_spread' or pi>=ri:
        raise ValueError('unknown PME mesh producer')
    if not isinstance(r,ast.Assign) or ast.unparse(r.targets[0])!='mesh_fft' or ast.unparse(r.value.func)!='torch.fft.rfftn':
        raise ValueError('unknown PME mesh final reader')
    if ast.unparse(body[ri+1])!='del mesh_grid':raise ValueError('PME mesh must be released immediately')
    return hashlib.sha256(source.encode()).hexdigest()


def lower_spread(source, *, batched=False):
    tree=ast.parse(source);found=[]
    class Allocate(ast.NodeTransformer):
        def visit_Call(self,node):
            self.generic_visit(node)
            if ast.unparse(node.func)=='torch.zeros':
                shape='(num_systems, mesh_nx, mesh_ny, mesh_nz)' if batched else '(mesh_nx, mesh_ny, mesh_nz)'
                if len(node.args)!=1 or ast.unparse(node.args[0])!=shape:
                    raise ValueError('spread allocation shape changed')
                if {k.arg:ast.unparse(k.value) for k in node.keywords}!=dict(device='positions.device',dtype='input_dtype'):
                    raise ValueError('spread allocation dtype/device changed')
                found.append(node)
                call='_allocate_padded(mesh_nx, mesh_ny, mesh_nz, positions, num_systems)' if batched else '_allocate_padded(mesh_nx, mesh_ny, mesh_nz, positions)'
                return ast.parse(call,mode='eval').body
            return node
    tree=Allocate().visit(tree)
    if len(found)!=1:raise ValueError('spread allocation ownership changed')
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)+'\n'


class Plans:
    def __init__(self,record):
        import torch
        from erstream.backends.dpa4c.lr_cufft_runtime import cufft_library
        library=cufft_library(torch)
        if not library.is_file():raise RuntimeError('qualified cuFFT runtime library missing')
        self.library=ctypes.CDLL(str(library));self.entries={};self.record=record
        record['cufft_library']=str(library);record['cufft_sha256']=hashlib.sha256(library.read_bytes()).hexdigest()
        self.library.cufftCreate.argtypes=[ctypes.POINTER(ctypes.c_int)]
        self.library.cufftSetAutoAllocation.argtypes=[ctypes.c_int,ctypes.c_int]
        self.library.cufftMakePlanMany.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.POINTER(ctypes.c_int),ctypes.POINTER(ctypes.c_int),ctypes.c_int,ctypes.c_int,ctypes.POINTER(ctypes.c_int),ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.POINTER(ctypes.c_size_t)]
        self.library.cufftSetWorkArea.argtypes=[ctypes.c_int,ctypes.c_void_p]
        self.library.cufftSetStream.argtypes=[ctypes.c_int,ctypes.c_void_p]
        self.library.cufftExecD2Z.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p]
        self.library.cufftDestroy.argtypes=[ctypes.c_int]
    def check(self,name,*args):
        code=getattr(self.library,name)(*args)
        if code:raise RuntimeError(f'{name} failed: cuFFT status {code}')
    def execute(self,padded,nz,batch):
        import torch
        key=(str(padded.device),nz,batch)
        if key not in self.entries:
            if len(self.entries)>=4:raise RuntimeError('bounded cuFFT plan budget exceeded')
            handle=ctypes.c_int();self.check('cufftCreate',ctypes.byref(handle))
            try:
                self.check('cufftSetAutoAllocation',handle,0)
                n=ctypes.c_int(nz);ie=ctypes.c_int(2*(nz//2+1));oe=ctypes.c_int(nz//2+1);size=ctypes.c_size_t()
                self.check('cufftMakePlanMany',handle,1,ctypes.byref(n),ctypes.byref(ie),1,ie.value,ctypes.byref(oe),1,oe.value,0x6a,batch,ctypes.byref(size))
                workspace=torch.empty(size.value,dtype=torch.uint8,device=padded.device)
                self.check('cufftSetWorkArea',handle,workspace.data_ptr())
            except BaseException:
                self.library.cufftDestroy(handle);raise
            self.entries[key]=(handle,workspace)
            self.record['plans'].append(dict(device=str(padded.device),nz=nz,batch=batch,workspace_bytes=size.value))
        handle,workspace=self.entries[key]
        self.check('cufftSetStream',handle,torch.cuda.current_stream(padded.device).cuda_stream)
        self.check('cufftExecD2Z',handle,padded.data_ptr(),padded.data_ptr())
        padded.record_stream(torch.cuda.current_stream(padded.device));workspace.record_stream(torch.cuda.current_stream(padded.device))
    def close(self):
        import torch
        for handle,workspace in self.entries.values():
            torch.cuda.synchronize(workspace.device);self.check('cufftDestroy',handle)
        self.entries.clear()


@contextmanager
def padded_pme_forward(plane_tile=8):
    import torch
    from erstream.backends.dpa4c.runtime_ops import sto_pme_plan as planner
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_bounded_fft as bounded
    from nvalchemiops.torch import spline
    if plane_tile!=8:raise ValueError('unqualified FFT plane tile')
    source=producer_source(spline._spread_forward_launch,"_spread_forward_launch")[0];lowered=lower_spread(source)
    batch_source=producer_source(spline._batch_spread_forward_launch,"_batch_spread_forward_launch")[0];batch_lowered=lower_spread(batch_source,batched=True)
    record=dict(programs=[],plans=[],spread_calls=0,forward_calls=0,fallback_calls=0,
        padded_allocations=0,full_forward_spectrum_allocations=0,batch_spread_source_sha256=hashlib.sha256(batch_source.encode()).hexdigest(),batch_spread_lowered_sha256=hashlib.sha256(batch_lowered.encode()).hexdigest(),
        spread_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        spread_lowered_sha256=hashlib.sha256(lowered.encode()).hexdigest(),
        contract='Fresh padded spread allocation, last-use FP64 FFT donation; unchanged grid, stencil and normalization')
    plans=Plans(record);owned={}
    def allocate(nx,ny,nz,positions,num_systems=None):
        if num_systems not in (None,1):raise RuntimeError('padded spread supports one system')
        parent=torch.zeros((nx,ny,2*(nz//2+1)),device=positions.device,dtype=positions.dtype)
        mesh=parent[:,:,:nz]
        if num_systems==1:mesh=mesh.unsqueeze(0)
        owned[mesh.data_ptr()]=(mesh,parent);record['padded_allocations']+=1
        return mesh
    ns=dict(inspect.unwrap(spline._spread_forward_launch).__globals__,_allocate_padded=allocate)
    exec(compile(lowered,'<dpa4clr-padded-spread>','exec'),ns);spread_launch=ns['_spread_forward_launch']
    exec(compile(batch_lowered,'<dpa4clr-padded-batch-spread>','exec'),ns);batch_launch=ns['_batch_spread_forward_launch']
    original_lower=planner.lower_lifetimes;original_fft=bounded.rfftn
    def forward(value,norm='backward',dim=(-3,-2,-1),*,plane_tile=8):
        item=owned.pop(value.data_ptr(),None)
        if item is None:
            record['fallback_calls']+=1
            return original_fft(value,norm=norm,dim=dim,plane_tile=plane_tile)
        mesh,parent=item
        if value is not mesh or norm not in (None,'backward') or tuple(dim)!=tuple(range(value.ndim-3,value.ndim)) or torch.is_grad_enabled():
            raise RuntimeError('compiler-owned FFT contract changed')
        nx,ny,nz=mesh.shape[-3:];nc=nz//2+1
        if torch.cuda.is_current_stream_capturing():raise RuntimeError('padded FFT capture is not qualified')
        spectrum=torch.view_as_complex(parent.reshape(nx,ny,nc,2))
        for begin in range(0,nx,plane_tile):
            region=parent[begin:begin+plane_tile]
            plans.execute(region,nz,len(region)*ny)
        for begin in range(0,nx,plane_tile):
            region=spectrum[begin:begin+plane_tile];region.copy_(torch.fft.fft(region,dim=1,norm=norm))
        for begin in range(0,nc,plane_tile):
            region=spectrum[:,:,begin:begin+plane_tile];region.copy_(torch.fft.fft(region,dim=0,norm=norm))
        record['forward_calls']+=1
        return spectrum.unsqueeze(0) if value.ndim==4 else spectrum
    def lower(function,output):
        compiled,provenance=original_lower(function,output)
        proof=prove_mesh_last_use(output.read_text());original_spread=compiled.__globals__['spline_spread']
        def spread(positions,values,cell,mesh_dims,spline_order=4,batch_idx=None,cell_inv_t=None):
            if (torch.is_grad_enabled() or positions.device.type!='cuda' or positions.dtype!=torch.float64
                    or cell.numel()!=9 or cell_inv_t is None):
                return original_spread(positions,values,cell,mesh_dims,spline_order,batch_idx,cell_inv_t)
            record['spread_calls']+=1
            if batch_idx is not None:return batch_launch(positions,values,batch_idx,cell_inv_t,1,mesh_dims,spline_order)
            return spread_launch(positions,values,cell_inv_t,mesh_dims,spline_order)
        compiled.__globals__['spline_spread']=spread
        provenance['forward_mesh_ownership']='padded spread grid donated after sole FFT read'
        record['programs'].append(dict(source=str(output),last_use_sha256=proof))
        return compiled,provenance
    planner.lower_lifetimes=lower;bounded.rfftn=forward
    try:yield record
    finally:
        planner.lower_lifetimes=original_lower;bounded.rfftn=original_fft
        plans.close();owned.clear()
