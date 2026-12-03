# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Eliminate all-zero per-atom batch IDs for a proven single PME system.

Use the library's unbatched spread/gather path; keep the physical grid,
charge conversion, self correction, first derivatives and cell input unchanged.
"""
import ast
from contextlib import contextmanager
import hashlib
import inspect
from pathlib import Path
import textwrap
from types import MethodType


def lower_source(source):
    tree=ast.parse(source);function=tree.body[0]
    if not isinstance(function,ast.FunctionDef) or function.name!='forward':raise ValueError('PME term forward changed')
    assignments=[node for node in ast.walk(function) if isinstance(node,ast.Assign)
        and len(node.targets)==1 and ast.unparse(node.targets[0])=='batch_idx']
    expected='torch.repeat_interleave(torch.arange(nf, dtype=torch.int32, device=coord.device), nloc)'
    if len(assignments)!=1 or ast.unparse(assignments[0].value)!=expected:
        raise ValueError('single-system batch producer changed')
    # Preserve the native three-dimensional cell and cached k-vector layout.
    # PME itself selects batching only from batch_idx, not cell rank.
    assignments[0].value=ast.Constant(value=None)
    calls=[node for node in ast.walk(function) if isinstance(node,ast.Call)
        and ast.unparse(node.func)=='self._pme']
    if len(calls)!=1:raise ValueError('native PME call changed')
    call=calls[0]
    if [ast.unparse(arg) for arg in call.args]!=['positions','charges','cell','batch_idx'] or call.keywords:
        raise ValueError('PME physical inputs changed')
    return ast.unparse(ast.fix_missing_locations(tree))+'\n'


def prove_pme_source(source):
    tree = ast.parse(source)
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and ast.unparse(node.func) == 'pme_reciprocal_space']
    if len(calls) != 1:
        raise ValueError('native PME call changed')
    call = calls[0]
    if [ast.unparse(arg) for arg in call.args] != ['positions', 'charges', 'cell']:
        raise ValueError('PME physical inputs changed')
    keywords={key.arg:ast.unparse(key.value) for key in call.keywords}
    if keywords.get('batch_idx')!='batch_idx' or keywords.get('energy_reduction')!="'atom'":
        raise ValueError('PME atom-energy convention changed')
    return hashlib.sha256(source.encode()).hexdigest()


@contextmanager
def single_system_pme(term,output):
    import torch
    from deepmd_lr.lr.term import LongRangeEnergy
    if type(term) is not LongRangeEnergy or term.method!='pme' or term.slab_correction or not all(term.pbc):
        raise ValueError('single periodic native PME term required')
    original=term.forward
    if 'forward' in term.__dict__ or original.__func__ is not LongRangeEnergy.forward:
        raise ValueError('PME forward is already owned')
    source=textwrap.dedent(inspect.getsource(original));lowered=lower_source(source)
    pme_sha = prove_pme_source(textwrap.dedent(inspect.getsource(term._pme)))
    path=Path(output)/'single_system_pme.py';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(lowered)
    namespace=dict(original.__func__.__globals__);exec(compile(lowered,str(path),'exec'),namespace)
    compiled=namespace['forward']
    record=dict(calls=0,batch_id_allocations=0,elided_batch_id_bytes_sum=0,restored=False,pme_source_sha256=pme_sha,
        programs=[dict(path=str(path.resolve()),source_sha256=hashlib.sha256(source.encode()).hexdigest(),
            lowered_sha256=hashlib.sha256(lowered.encode()).hexdigest())],
        contract='one FP64 periodic system; native unbatched spline/PME; unchanged cell, mesh, energies, gradients and virial')
    def forward(self,coord,charge,box,mask=None):
        if (self is not term or self.method!='pme' or self.slab_correction or not all(self.pbc)
                or coord.ndim!=3 or coord.shape[0]!=1 or coord.shape[2]!=3
                or charge.shape!=coord.shape[:2] or box is None or box.numel()!=9):
            raise RuntimeError('single-system PME semantic contract changed')
        if coord.dtype!=torch.float64 or charge.dtype!=torch.float64 or box.dtype!=torch.float64:
            raise RuntimeError('single-system PME requires FP64 physical inputs')
        record['calls']+=1;record['elided_batch_id_bytes_sum']+=coord.shape[1]*4
        return compiled(self,coord,charge,box,mask)
    term.forward=MethodType(forward,term)
    try:yield record
    finally:
        del term.forward;record['restored']=True
