# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Readonly cached PME gradients at a source-proved unit energy cotangent.

Only a scoped global inference sum and first backward may alias the detached
PME derivative caches. No values are modified; unsupported cotangents, training,
second derivatives and unowned calls retain the original backward.
"""
import ast
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import inspect
from pathlib import Path
import textwrap

_ACTIVE=ContextVar('dpa4clr_pme_unit_gradient',default=False)


def prove_unit_seed(source):
    tree=ast.parse(source);function=tree.body[0]
    if not isinstance(function,ast.FunctionDef) or function.name!='_long_range_global':
        raise ValueError('global LR producer changed')
    def assignments(name):
        return [n for n in ast.walk(function) if isinstance(n,ast.Assign) and
            any(isinstance(t,ast.Name) and t.id==name for t in n.targets)]
    expected={'atom_energy':'term(coord_in, charge, cell_in, **moments)',
        'total':'atom_energy.sum()','grads':'dict(zip(leaves, torch.autograd.grad(total, list(leaves.values())), strict=True))'}
    for name,value in expected.items():
        found=assignments(name)
        if len(found)!=1 or ast.unparse(found[0].value)!=value:
            raise ValueError('unit summed-energy first-gradient source changed: '+name)
    for name in expected:
        stores=[n for n in ast.walk(function) if isinstance(n,ast.Name) and n.id==name and isinstance(n.ctx,ast.Store)]
        if len(stores)!=1:raise ValueError('summed-energy intermediate reassigned: '+name)
    calls=[n for n in ast.walk(function) if isinstance(n,ast.Call) and ast.unparse(n.func)=='torch.autograd.grad']
    if len(calls)!=1:raise ValueError('global derivative root changed')
    return hashlib.sha256(source.encode()).hexdigest()


def prove_cached_backward(source):
    tree=ast.parse(source);function=tree.body[0]
    returns=[n for n in function.body if isinstance(n,ast.Return)]
    if len(returns)!=1 or not isinstance(returns[-1].value,ast.Tuple) or len(returns[-1].value.elts)!=19:
        raise ValueError('cached PME backward return ABI changed')
    values=[ast.unparse(n) for n in returns[-1].value.elts]
    if values!=['grad_positions','grad_charges','grad_cell']+['None']*16:
        raise ValueError('cached PME backward gradient ABI changed')
    tail={ast.unparse(n.targets[0]):ast.unparse(n.value) for n in function.body
        if isinstance(n,ast.Assign) and len(n.targets)==1}
    expected={'grad_positions':'cached_dEdR * atom_scale.unsqueeze(-1) if ctx.need_pos else None',
        'grad_charges':'cached_dEdq * atom_scale if ctx.need_charge else None',
        'grad_cell':'cached_dEdcell * system_scale if ctx.need_cell else None'}
    if any(tail.get(name)!=value for name,value in expected.items()):
        raise ValueError('cached PME backward scaling changed')
    saved=tail.get('(positions, charges, cell, alpha, batch_idx, k_vectors, k_squared, volume, cell_inv_t, moduli_x, moduli_y, moduli_z, cached_dEdR, cached_dEdq, cached_dEdcell)')
    if saved!='ctx.saved_tensors':raise ValueError('cached PME saved-state ABI changed')
    return hashlib.sha256(source.encode()).hexdigest()


def alias_first_gradients(ctx):
    saved=ctx.saved_tensors
    return (saved[12] if ctx.need_pos else None,saved[13] if ctx.need_charge else None,
        saved[14] if ctx.need_cell else None,*([None]*16))


def unit_metadata(gradient,n):
    return gradient.numel()==n and n>0 and all(size<=1 or stride==0
        for size,stride in zip(gradient.shape,gradient.stride(),strict=True))


@contextmanager
def readonly_unit_pme_gradients(output):
    import torch
    from deepmd_lr.nvalchemi import driver
    from nvalchemiops.torch.interactions.electrostatics import pme
    root=driver._long_range_global;original=pme._PMEReciprocalCachedFirstGrad.backward
    original_forward=pme._PMEReciprocalCachedFirstGrad.forward
    backward_source=textwrap.dedent(inspect.getsource(original));backward_sha=prove_cached_backward(backward_source)
    if original.__module__!=pme.__name__:raise ValueError('cached PME backward already replaced')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    path=output/'original_cached_backward.py';path.write_text(backward_source)
    seen=set();proofs=[]
    def audit(function):
        if id(function) in seen:return
        seen.add(id(function))
        if function.__name__=='_long_range_global':
            source=textwrap.dedent(inspect.getsource(function));digest=prove_unit_seed(source)
            target=output/('unit_driver_'+str(len(proofs))+'.py');target.write_text(source)
            proofs.append(dict(path=str(target.resolve()),sha256=digest))
        for value in inspect.getclosurevars(function).nonlocals.values():
            if inspect.isfunction(value):audit(value)
    audit(root)
    if not proofs:raise ValueError('source-proved summed-energy driver not found')
    record=dict(calls=0,owned_forward_calls=0,fallback_calls=0,aliased_bytes=0,driver_programs=proofs,
        forward_source_sha256=hashlib.sha256(textwrap.dedent(inspect.getsource(original_forward)).encode()).hexdigest(),
        backward_program=str(path.resolve()),backward_source_sha256=backward_sha,
        contract='owned global summed energy; unit expanded cotangent; readonly detached FP64 cached first gradients')
    def evaluate(*args,**kwargs):
        token=_ACTIVE.set(True)
        try:return root(*args,**kwargs)
        finally:_ACTIVE.reset(token)
    def forward(ctx,*args):
        # Autograd backward may run on a worker thread that does not inherit
        # Python ContextVars. Ownership follows this exact ctx, not the thread.
        ctx._dpa4clr_unit_owned=_ACTIVE.get()
        if ctx._dpa4clr_unit_owned:record['owned_forward_calls']+=1
        return original_forward(ctx,*args)
    def backward(ctx,gradient):
        supported=(getattr(ctx,'_dpa4clr_unit_owned',False) and not torch.is_grad_enabled() and ctx.energy_reduction=='atom'
            and ctx.num_systems==1 and not getattr(ctx,'_dpa4clr_unit_used',False))
        if supported:
            saved=ctx.saved_tensors;positions=saved[0]
            supported=(positions.device.type=='cuda' and positions.dtype==torch.float64
                and gradient.device==positions.device and gradient.dtype==torch.float64
                and unit_metadata(gradient,positions.shape[0]))
            if supported:
                caches=[t for t,needed in zip(saved[12:15],(ctx.need_pos,ctx.need_charge,ctx.need_cell),strict=True) if needed]
                supported=all(isinstance(t,torch.Tensor) and not t.requires_grad and t.dtype==torch.float64
                    and t.device==positions.device for t in caches)
        if not supported:
            record['fallback_calls']+=1;return original(ctx,gradient)
        ctx._dpa4clr_unit_used=True
        record['calls']+=1;record['aliased_bytes']+=sum(t.numel()*t.element_size() for t in caches)
        return alias_first_gradients(ctx)
    driver._long_range_global=evaluate
    pme._PMEReciprocalCachedFirstGrad.forward=staticmethod(forward)
    pme._PMEReciprocalCachedFirstGrad.backward=staticmethod(backward)
    try:yield record
    finally:
        pme._PMEReciprocalCachedFirstGrad.backward=staticmethod(original)
        pme._PMEReciprocalCachedFirstGrad.forward=staticmethod(original_forward);driver._long_range_global=root
