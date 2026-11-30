# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Consume a source-proved private PME force as its negative first gradient.

The native reciprocal implementation creates a fresh positive force tensor.
Only the owned unit-first-backward path may negate it in place at its last
positive-value read. Caller force storage, geometry and charge storage cannot
be donated. The cell derivative continues reading the negative cached gradient.
"""
import ast
from contextlib import contextmanager
import hashlib
import inspect
from pathlib import Path
import textwrap

NAME = '_owned_negative_pme_force'


def lower_forward(source):
    tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef) or tree.body[0].name != 'forward':
        raise ValueError('native cached forward ABI changed')
    function = tree.body[0]
    assignments = [(i, node) for i, node in enumerate(function.body) if isinstance(node, ast.Assign)
                   and len(node.targets) == 1 and ast.unparse(node.targets[0]) == 'cached_dEdR']
    if len(assignments) != 1:
        raise ValueError('unique cached position gradient required')
    index, target = assignments[0]
    if ast.unparse(target.value) != '-forces if need_forces else None':
        raise ValueError('native cached force sign producer changed')
    for statement in function.body[index+1:]:
        if any(isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in ('forces', 'impl_out')
               for node in ast.walk(statement)):
            raise ValueError('positive PME force has a later reader')
    saves = [n for n in ast.walk(function) if isinstance(n, ast.Call) and ast.unparse(n.func) == 'ctx.save_for_backward']
    if len(saves) != 1 or [ast.unparse(n) for n in saves[0].args][-3:] != ['cached_dEdR', 'cached_dEdq', 'cached_dEdcell']:
        raise ValueError('cached gradient ownership ABI changed')
    cells = [n for n in ast.walk(function) if isinstance(n, ast.Call) and ast.unparse(n.func) == '_pme_cell_grad_from_virial']
    if len(cells) != 1 or ast.unparse(cells[0].args[1]) != 'cached_dEdR':
        raise ValueError('cell derivative must read the negative cached gradient')
    if [ast.unparse(n) for n in function.decorator_list] != ['staticmethod']:
        raise ValueError('native forward method descriptor changed')
    function.decorator_list = []  # Reinstalled as staticmethod by the scoped owner.
    target.value = ast.parse(NAME+'(forces, positions, charges, energies) if need_forces else None', mode='eval').body
    return ast.unparse(ast.fix_missing_locations(tree))+'\n'


def prove_fresh_force(source):
    tree = ast.parse(source)
    targets = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and len(n.targets) == 1
               and ast.unparse(n.targets[0]) == 'forces']
    expected = ['None', 'torch.zeros(num_atoms, 3, device=device, dtype=input_dtype) if compute_forces else None',
                '2.0 * gathered_force', '2.0 * cached_gathered_force']
    if [ast.unparse(n.value) for n in targets] != expected:
        raise ValueError('native fresh force producer changed')
    return hashlib.sha256(source.encode()).hexdigest()


@contextmanager
def owned_negative_pme_force(evaluator, output):
    import torch
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_pme_unit_gradient as unit
    from nvalchemiops.torch.interactions.electrostatics import pme
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    record = dict(calls=0, in_place_bytes_sum=0, caller_force_aliases=0,
                  programs=[], restored=False,
                  contract='fresh private FP64 PME force consumed at last positive-value read; caller outputs never donated; cell derivative reads unchanged negative cached gradient; owned unit first backward only')
    producer = textwrap.dedent(inspect.getsource(pme._pme_reciprocal_space_impl))
    record['fresh_force_producer_sha256'] = prove_fresh_force(producer)
    original_factory = unit.readonly_unit_pme_gradients
    factory_calls = 0
    def negative(forces, positions, charges, energies):
        if (not unit._ACTIVE.get() or torch.is_grad_enabled() or torch.cuda.is_current_stream_capturing()
                or type(forces) is not torch.Tensor or forces.device != evaluator.home
                or forces.dtype != torch.float64 or forces.requires_grad
                or tuple(forces.shape) != (evaluator.n_atoms, 3) or not forces.is_contiguous()):
            raise RuntimeError('unowned private PME force cannot be consumed')
        pointer = forces.untyped_storage().data_ptr()
        if any(value.untyped_storage().data_ptr() == pointer for value in (evaluator.forces, positions, charges, energies)):
            record['caller_force_aliases'] += 1
            raise RuntimeError('PME force aliases protected caller/input storage')
        record['calls'] += 1
        record['in_place_bytes_sum'] += forces.numel()*forces.element_size()
        return forces.neg_()
    @contextmanager
    def factory(directory):
        nonlocal factory_calls
        factory_calls += 1
        if factory_calls != 1:
            raise RuntimeError('one cached-force forward owner required')
        original = pme._PMEReciprocalCachedFirstGrad.forward
        if original.__module__ != pme.__name__:
            raise ValueError('native cached forward already owned')
        source = textwrap.dedent(inspect.getsource(original))
        lowered = lower_forward(source)
        path = output/'owned_cached_forward.py'
        path.write_text(lowered)
        original_path = output/'original_cached_forward.py'
        original_path.write_text(source)
        namespace = dict(original.__globals__)
        if NAME in namespace:
            raise ValueError('private force callback namespace already owned')
        namespace[NAME] = negative
        exec(compile(lowered, str(path), 'exec'), namespace)
        compiled = namespace['forward']
        record['programs'].append(dict(path=str(path.resolve()), original_path=str(original_path.resolve()),
            source_sha256=hashlib.sha256(source.encode()).hexdigest(), lowered_sha256=hashlib.sha256(lowered.encode()).hexdigest()))
        pme._PMEReciprocalCachedFirstGrad.forward = staticmethod(compiled)
        try:
            with original_factory(directory) as ownership:
                yield ownership
        finally:
            pme._PMEReciprocalCachedFirstGrad.forward = staticmethod(original)
    unit.readonly_unit_pme_gradients = factory
    try:
        yield record
    finally:
        unit.readonly_unit_pme_gradients = original_factory
        record['restored'] = True
