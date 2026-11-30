# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Borrow the caller-owned force output for the transient PME gather result.

The prior force has already been consumed by the caller on the same stream.
Gather overwrites/zeros this dedicated output. Cached PME position gradients
are separate tensors; final observable assembly writes the caller output only
once those gradients have been consumed. No physical expression is changed.
"""
import ast
from contextlib import contextmanager
import hashlib
import inspect
from pathlib import Path

NAME='_borrow_owned_pme_force'


def lower_force_output(source):
    tree=ast.parse(source)
    assignments=[node for node in ast.walk(tree) if isinstance(node,ast.Assign)
        and len(node.targets)==1 and ast.unparse(node.targets[0])=='forces']
    expected='torch.zeros((num_atoms, 3), device=positions.device, dtype=input_dtype)'
    if len(assignments)!=1 or ast.unparse(assignments[0].value)!=expected:
        raise ValueError('PME force output allocation contract changed')
    assignments[0].value=ast.parse(NAME+'(num_atoms, positions, input_dtype)',mode='eval').body
    return ast.unparse(ast.fix_missing_locations(tree))+'\n'


@contextmanager
def borrowed_pme_force_buffer(evaluator,output):
    import torch
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_inverse_arena as inverse
    from nvalchemiops.torch import spline
    from ..compat.toolkit_ops import producer_source
    for name in ('_gather_with_force_forward_launch','_batch_gather_with_force_forward_launch'):
        producer_source(getattr(spline,name),name)
    target=evaluator.forces
    if (target.device.type!='cuda' or target.dtype!=torch.float64 or target.requires_grad
            or tuple(target.shape)!=(evaluator.n_atoms,3) or not target.is_contiguous()
            or not evaluator._whole_system):
        raise ValueError('dedicated contiguous FP64 whole-system caller force output required')
    pointer=target.data_ptr();storage=target.untyped_storage().data_ptr()
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    record=dict(programs=[],calls=0,full_force_allocations=0,borrowed_bytes=target.numel()*target.element_size(),
        target_pointer=pointer,ownership='caller force output borrowed until PME gradients finish; single current stream')
    def borrow(num_atoms,positions,input_dtype):
        if (torch.is_grad_enabled() or input_dtype!=torch.float64 or positions.dtype!=torch.float64
                or positions.device!=target.device or num_atoms!=evaluator.n_atoms
                or target.data_ptr()!=pointer or evaluator.forces is not target
                or positions.untyped_storage().data_ptr()==storage
                or torch.cuda.is_current_stream_capturing()):
            raise RuntimeError('PME force buffer ownership/shape/stream contract changed')
        record['calls']+=1
        return target.zero_()
    namespaces={id(inspect.unwrap(getattr(spline,name)).__globals__):inspect.unwrap(getattr(spline,name)).__globals__
        for name in ('_gather_with_force_forward_launch','_batch_gather_with_force_forward_launch')}
    if any(NAME in namespace for namespace in namespaces.values()):
        raise RuntimeError('PME force buffer namespace is already owned')
    original=inverse.lower_gather
    def lower(source):
        pitched=original(source);generated=lower_force_output(pitched)
        function=ast.parse(generated).body[0].name
        path=output/(function+'.py');path.write_text(generated)
        record['programs'].append(dict(name=function,path=str(path.resolve()),
            source_sha256=hashlib.sha256(source.encode()).hexdigest(),
            pitched_sha256=hashlib.sha256(pitched.encode()).hexdigest(),
            lowered_sha256=hashlib.sha256(generated.encode()).hexdigest()))
        return generated
    try:
        for namespace in namespaces.values():namespace[NAME]=borrow
        inverse.lower_gather=lower
        yield record
    finally:
        inverse.lower_gather=original
        for namespace in namespaces.values():namespace.pop(NAME,None)
