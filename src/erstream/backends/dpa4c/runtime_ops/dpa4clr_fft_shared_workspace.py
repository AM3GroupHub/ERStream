# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Share explicit cuFFT workspace across sequential single-stream plans.

cuFFT expressions, plan descriptors and data buffers are unchanged. Growth
rebinds all live handles; the old tensor remains protected by record_stream.
The context must enclose the plan-owning contexts so they close first.
"""
import ast
from contextlib import contextmanager
import hashlib
import inspect
from pathlib import Path
import textwrap
import weakref

ACQUIRE='_owned_fft_workspace_acquire'
BIND='_owned_fft_workspace_bind'


def lower_execute(source):
    tree=ast.parse(source)
    if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef) or tree.body[0].name!='execute':
        raise ValueError('FFT execution ABI changed')
    fn=tree.body[0]
    allocations=[n for n in ast.walk(fn) if isinstance(n,ast.Assign)
                 and len(n.targets)==1 and ast.unparse(n.targets[0])=='workspace']
    expected='torch.empty(size.value, dtype=torch.uint8, device='
    if len(allocations)!=1 or not ast.unparse(allocations[0].value).startswith(expected):
        raise ValueError('unique explicit FFT workspace required')
    device=next(k.value for k in allocations[0].value.keywords if k.arg=='device')
    if ast.unparse(device) not in ('padded.device','spectrum.device'):
        raise ValueError('FFT workspace device changed')
    if ast.unparse(allocations[0].value)!=expected+ast.unparse(device)+')':
        raise ValueError('FFT workspace allocation changed')
    loads=[(i,n) for i,n in enumerate(fn.body) if isinstance(n,ast.Assign)
           and len(n.targets)==1 and ast.unparse(n.targets[0])=='(handle, workspace)']
    if len(loads)!=1 or ast.unparse(loads[0][1].value)!='self.entries[key]':
        raise ValueError('FFT plan/workspace reader changed')
    calls=[n for n in ast.walk(fn) if isinstance(n,ast.Call) and ast.unparse(n.func)=='self.check']
    names=[ast.literal_eval(n.args[0]) for n in calls]
    if names.count('cufftSetWorkArea')!=1 or names.count('cufftSetAutoAllocation')!=1:
        raise ValueError('explicit FFT workspace ownership changed')
    if not any(ast.unparse(n)=="self.check('cufftSetAutoAllocation', handle, 0)" for n in calls):
        raise ValueError('automatic FFT allocation forbidden')
    allocations[0].value=ast.parse(ACQUIRE+'(self, key, size.value, '+ast.unparse(device)+')',mode='eval').body
    fn.body.insert(loads[0][0]+1,ast.parse('workspace = '+BIND+'(self, key)').body[0])
    return ast.unparse(ast.fix_missing_locations(tree))+'\n'


@contextmanager
def shared_fft_workspace(output):
    import torch
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_padded_fft as forward
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_inverse_arena as inverse
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    record=dict(acquire_calls=0,bind_calls=0,growths=0,max_required_bytes=0,
        native_workspace_bytes_sum=0,plans=[],programs=[],restored=False,
        contract='private explicit workspace; sequential plans on one device/current stream; no CUDA capture; descriptors and FP64 FFTs unchanged; growth rebinds live handles and protects retired storage with record_stream')
    workspace=None;device=None;stream=None
    owners=weakref.WeakKeyDictionary()
    def guard(request_device):
        nonlocal device,stream
        current=torch.cuda.current_stream(request_device)
        if torch.is_grad_enabled() or torch.cuda.is_current_stream_capturing():
            raise RuntimeError('shared FFT workspace requires uncaptured no-grad inference')
        if device is None:device=request_device;stream=current
        if request_device!=device or current!=stream:
            raise RuntimeError('shared FFT workspace cannot cross devices or streams')
    def acquire(owner,key,size,request_device):
        nonlocal workspace
        guard(request_device)
        if type(size) is not int or size<0 or key in owners.get(owner,{}):
            raise RuntimeError('invalid or duplicate FFT workspace requirement')
        owners.setdefault(owner,{})[key]=size
        record['acquire_calls']+=1;record['native_workspace_bytes_sum']+=size
        record['max_required_bytes']=max(record['max_required_bytes'],size)
        record['plans'].append(dict(kind=type(owner).__name__,key=list(key),required_bytes=size))
        if workspace is None or workspace.numel()<max(1,size):
            previous=workspace
            workspace=torch.empty(max(1,size),dtype=torch.uint8,device=request_device)
            if previous is not None:previous.record_stream(stream)
            for existing in list(owners):
                for entry,(handle,old) in list(existing.entries.items()):
                    existing.check('cufftSetWorkArea',handle,workspace.data_ptr())
                    existing.entries[entry]=(handle,workspace)
            record['growths']+=1
        return workspace
    def bind(owner,key):
        guard(workspace.device)
        if key not in owners.get(owner,{}) or owners[owner][key]>workspace.numel():
            raise RuntimeError('FFT plan has no owned workspace requirement')
        handle,_=owner.entries[key]
        owner.check('cufftSetWorkArea',handle,workspace.data_ptr())
        owner.entries[key]=(handle,workspace)
        record['bind_calls']+=1
        return workspace
    originals=[]
    try:
        for cls in (forward.Plans,inverse.InversePlans):
            original=cls.execute;source=textwrap.dedent(inspect.getsource(original))
            if original.__module__ not in (forward.__name__,inverse.__name__):
                raise ValueError('FFT execution already owned')
            lowered=lower_execute(source)
            path=output/(cls.__name__+'_shared_execute.py');path.write_text(lowered)
            original_path=output/(cls.__name__+'_original_execute.py');original_path.write_text(source)
            scope=dict(original.__globals__);scope.update({ACQUIRE:acquire,BIND:bind})
            exec(compile(lowered,str(path),'exec'),scope)
            originals.append((cls,original));cls.execute=scope['execute']
            record['programs'].append(dict(path=str(path.resolve()),original_path=str(original_path.resolve()),
                source_sha256=hashlib.sha256(source.encode()).hexdigest(),lowered_sha256=hashlib.sha256(lowered.encode()).hexdigest()))
        yield record
    finally:
        for cls,original in reversed(originals):cls.execute=original
        # All dependent plan contexts must already have closed their handles.
        if any(owner.entries for owner in owners):
            raise RuntimeError('shared FFT workspace retired before dependent plans closed')
        workspace=None;owners.clear();record['restored']=True
