# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Own the private PME force through cached VJP and final LR force output.

The fresh positive force is negated at its last positive read, then consumed
as a positive returned force only after the entire first backward finishes.
This scope does not mutate caller/input storage or modify PME expressions.
"""
import ast
from contextlib import contextmanager
import hashlib
import inspect
from pathlib import Path
import textwrap

CONSUME = '_owned_consume_negative_pme_force'


def lower_global(source):
    tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef) or tree.body[0].name != '_long_range_global':
        raise ValueError('global force producer ABI changed')
    function = tree.body[0]
    outputs = [(i,n) for i,n in enumerate(function.body) if isinstance(n,ast.Assign)
               and len(n.targets)==1 and ast.unparse(n.targets[0])=='out']
    if len(outputs)!=1 or not isinstance(outputs[0][1].value,ast.Dict):
        raise ValueError('unique global observable map required')
    index,output=outputs[0]
    keys=[ast.literal_eval(key) for key in output.value.keys]
    if keys!=['charge','energy_long_range','atom_energy_long_range','force_long_range','dE_dq']:
        raise ValueError('global observable ownership ABI changed')
    target=keys.index('force_long_range')
    expected_outputs={
        'charge':'charge.reshape(-1).detach()',
        'energy_long_range':'total.detach()',
        'atom_energy_long_range':'atom_energy.reshape(-1).detach()',
        'dE_dq':'grad_charge.reshape(-1).detach()',
    }
    if any(ast.unparse(output.value.values[keys.index(key)])!=value
           for key,value in expected_outputs.items()):
        raise ValueError('other observables may escape coordinate gradient storage')
    if ast.unparse(output.value.values[target])!='-grad_coord.reshape(n_atoms, 3).detach()':
        raise ValueError('global force sign producer changed')
    for statement in function.body[index+1:]:
        parents={child:parent for parent in ast.walk(statement) for child in ast.iter_child_nodes(parent)}
        for node in ast.walk(statement):
            if isinstance(node,ast.Name) and isinstance(node.ctx,ast.Load) and node.id=='grad_coord':
                raise ValueError('negative coordinate gradient has a later reader')
            if isinstance(node,ast.Subscript) and isinstance(node.value,ast.Name) and node.value.id=='grads':
                if ast.unparse(node.slice)!='2':
                    raise ValueError('coordinate gradient tuple has a later reader')
            if isinstance(node,ast.Name) and isinstance(node.ctx,ast.Load) and node.id=='grads':
                parent=parents.get(node)
                if not isinstance(parent,ast.Subscript) or parent.value is not node or ast.unparse(parent.slice)!='2':
                    raise ValueError('coordinate gradient tuple has a later reader')
    gradients=[n for n in function.body if isinstance(n,ast.Assign) and len(n.targets)==1 and ast.unparse(n.targets[0])=='grads']
    if len(gradients)!=1 or ast.unparse(gradients[0].value)!='torch.autograd.grad(total, targets)':
        raise ValueError('complete first backward required before force consumption')
    gradient_index=function.body.index(gradients[0])
    # Reject even an apparently harmless alias: a retained view could observe
    # the sign change after this scope returns. Only the native tuple unpack
    # may occur between backward completion and observable construction.
    unpack=function.body[gradient_index+1:index]
    if len(unpack)!=1 or ast.unparse(unpack[0])!='grad_coord, grad_charge = (grads[0], grads[1])':
        raise ValueError('coordinate gradient ownership or backward order changed')
    for statement in function.body[:gradient_index]:
        if any(isinstance(node,ast.Name) and isinstance(node.ctx,ast.Load)
               and node.id in ('grad_coord','grads') for node in ast.walk(statement)):
            raise ValueError('coordinate gradient has an earlier escaped reader')
    output.value.values[target]=ast.parse(CONSUME+'(grad_coord, coord_t, charge_t, charge, atom_energy, grads)',mode='eval').body
    return ast.unparse(ast.fix_missing_locations(tree))+'\n'


@contextmanager
def owned_pme_force_flow(evaluator,output):
    import torch
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_pme_cached_force_alias as alias
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_charge_mask_cache as mask
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_pme_unit_gradient as unit
    from deepmd_lr.nvalchemi import driver
    from nvalchemiops.torch.interactions.electrostatics import pme
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    producer=textwrap.dedent(inspect.getsource(pme._pme_reciprocal_space_impl))
    record=dict(calls=0,output_consumptions=0,global_calls=0,in_place_bytes_sum=0,
        protected_aliases=0,forward_programs=[],global_programs=[],restored=False,
        fresh_force_producer_sha256=alias.prove_fresh_force(producer),
        contract='fresh private FP64 force -> negative cached first gradient -> positive returned LR force; last readers source-proved; entire first backward complete; protected caller/input/other-gradient storage never donated; same current stream')
    owner=None;factory_calls=0
    def pointer(value):return value.untyped_storage().data_ptr()
    def protect(value,others):
        if any(isinstance(other,torch.Tensor) and pointer(value)==pointer(other) for other in others):
            record['protected_aliases']+=1
            raise RuntimeError('PME force flow aliases protected storage')
    def negative(forces,positions,charges,energies):
        nonlocal owner
        if (owner is None or owner['pointer'] is not None or not unit._ACTIVE.get()
                or torch.is_grad_enabled() or torch.cuda.is_current_stream_capturing()
                or type(forces) is not torch.Tensor or forces.device!=evaluator.home
                or forces.dtype!=torch.float64 or forces.requires_grad
                or tuple(forces.shape)!=(evaluator.n_atoms,3) or not forces.is_contiguous()
                or torch.cuda.current_stream(forces.device)!=owner['stream']):
            raise RuntimeError('unowned private PME force cannot enter flow')
        protect(forces,(evaluator.forces,positions,charges,energies))
        owner['pointer']=pointer(forces)
        record['calls']+=1;record['in_place_bytes_sum']+=forces.numel()*forces.element_size()
        return forces.neg_()
    def consume(gradient,coord,raw_charge,charge,energy,gradients):
        if (owner is None or owner['consumed'] or not unit._ACTIVE.get()
                or type(gradient) is not torch.Tensor or gradient.requires_grad
                or gradient.device!=evaluator.home or gradient.dtype!=torch.float64
                or not gradient.is_contiguous() or gradient.numel()!=evaluator.n_atoms*3
                or gradient.storage_offset()!=0 or pointer(gradient)!=owner['pointer']
                or torch.cuda.current_stream(gradient.device)!=owner['stream']
                or torch.cuda.is_current_stream_capturing()):
            raise RuntimeError('negative first gradient is not the owned private PME force')
        protect(gradient,(evaluator.forces,coord,raw_charge,charge,energy,*gradients[1:]))
        result=gradient.reshape(evaluator.n_atoms,3).detach().neg_()
        owner['consumed']=True;record['output_consumptions']+=1
        record['in_place_bytes_sum']+=result.numel()*result.element_size()
        return result
    original_factory=unit.readonly_unit_pme_gradients
    @contextmanager
    def factory(directory):
        nonlocal owner,factory_calls
        factory_calls+=1
        if factory_calls!=1:raise RuntimeError('one complete PME force-flow owner required')
        original_forward=pme._PMEReciprocalCachedFirstGrad.forward
        if original_forward.__module__!=pme.__name__:raise ValueError('native cached forward already owned')
        native=textwrap.dedent(inspect.getsource(original_forward));lowered=alias.lower_forward(native)
        forward_path=output/'force_flow_cached_forward.py';forward_path.write_text(lowered)
        original_path=output/'original_cached_forward.py';original_path.write_text(native)
        namespace=dict(original_forward.__globals__)
        if alias.NAME in namespace:raise ValueError('private force forward namespace already owned')
        namespace[alias.NAME]=negative;exec(compile(lowered,str(forward_path),'exec'),namespace)
        record['forward_programs'].append(dict(path=str(forward_path.resolve()),original_path=str(original_path.resolve()),
            source_sha256=hashlib.sha256(native.encode()).hexdigest(),lowered_sha256=hashlib.sha256(lowered.encode()).hexdigest()))
        compiled=mask.owned_global_program(driver._long_range_global)
        source=textwrap.dedent(inspect.getsource(compiled));global_code=lower_global(source)
        path=output/'force_flow_global.py';path.write_text(global_code)
        prior_path=output/'original_mask_global.py';prior_path.write_text(source)
        if CONSUME in compiled.__globals__:raise ValueError('private force global namespace already owned')
        scope=dict(compiled.__globals__);scope[CONSUME]=consume
        exec(compile(global_code,str(path),'exec'),scope)
        record['global_programs'].append(dict(path=str(path.resolve()),original_path=str(prior_path.resolve()),
            source_sha256=hashlib.sha256(source.encode()).hexdigest(),lowered_sha256=hashlib.sha256(global_code.encode()).hexdigest()))
        previous_code=compiled.__code__;previous_root=driver._long_range_global
        def evaluate(*args,**kwargs):
            nonlocal owner
            if owner is not None:raise RuntimeError('PME force flow is not reentrant')
            owner=dict(pointer=None,consumed=False,stream=torch.cuda.current_stream(evaluator.home))
            record['global_calls']+=1
            try:
                result=previous_root(*args,**kwargs)
                if not owner['consumed'] or pointer(result['force_long_range'])!=owner['pointer']:
                    raise RuntimeError('owned positive LR force was not returned')
                return result
            finally:owner=None
        compiled.__globals__[CONSUME]=consume;compiled.__code__=scope[compiled.__name__].__code__
        pme._PMEReciprocalCachedFirstGrad.forward=staticmethod(namespace['forward'])
        driver._long_range_global=evaluate
        try:
            with original_factory(directory) as ownership:yield ownership
        finally:
            driver._long_range_global=previous_root
            pme._PMEReciprocalCachedFirstGrad.forward=staticmethod(original_forward)
            compiled.__code__=previous_code;compiled.__globals__.pop(CONSUME,None)
    unit.readonly_unit_pme_gradients=factory
    try:yield record
    finally:
        unit.readonly_unit_pme_gradients=original_factory
        owner=None;record['restored']=True
