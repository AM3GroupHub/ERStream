# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Uniform mixed policy: FP32 backbone, FP64 protected/root and Hermite state.

Input boundaries preserve FP64 external geometry and FP64 heads. The loader
normalizes and checks this contract independently of checkpoint storage dtype,
and checks again after cuEquivariance conversion and protected-state restoration.
"""
import contextlib
import torch

PROTECTED = ('readouts', 'charge_readouts', 'atomic_energies_fn', 'scale_shift', 'long_range_energy')


def protected_kernel_modules(model):
    """Only the installed Hermite evaluator may hold nested FP64 kernel state.

    This concrete type is audited with the same FP64 invariant as protected
    heads; arbitrary backbone buffers and other transforms get no exemption.
    """
    from .radial_lookup import HermiteWeights
    return {name: module for name, module in model.named_modules(remove_duplicate=False)
            if type(module) is HermiteWeights}


def _double_inputs(module, args):
    return tuple(x.to(torch.float64) if torch.is_tensor(x) and x.is_floating_point() else x for x in args)


def fp64_readouts(model):
    """Cast the protected modules of `model` to FP64 and make them convert their inputs; returns the model."""
    for name in PROTECTED:
        child = getattr(model, name, None)
        if child is None:
            continue
        targets = list(child) if isinstance(child, torch.nn.ModuleList) else [child]
        for t in targets:
            t.double()
            if not any(getattr(h, '__name__', '') == '_double_inputs' for h in t._forward_pre_hooks.values()):
                t.register_forward_pre_hook(_double_inputs)
    return model


BACKBONE = ('node_embedding', 'radial_embedding', 'spherical_harmonics', 'interactions', 'products')


def _cast_tree(value, dtype):
    if isinstance(value, torch.Tensor):
        return value.to(dtype) if value.is_floating_point() else value
    if isinstance(value, tuple):
        return tuple(_cast_tree(x, dtype) for x in value)
    if isinstance(value, list):
        return [_cast_tree(x, dtype) for x in value]
    if isinstance(value, dict):
        return {k: _cast_tree(v, dtype) for k, v in value.items()}
    return value


def _float_boundary(module, args, kwargs):
    return _cast_tree(args, torch.float32), _cast_tree(kwargs, torch.float32)


def _double_boundary(module, args, kwargs):
    return _cast_tree(args, torch.float64), _cast_tree(kwargs, torch.float64)


def protect_boundaries(model):
    for name in PROTECTED:
        child = getattr(model, name, None)
        if child is None:
            continue
        targets = list(child) if isinstance(child, torch.nn.ModuleList) else [child]
        for target in targets:
            if not any(h is _double_boundary for h in target._forward_pre_hooks.values()):
                target.register_forward_pre_hook(_double_boundary, with_kwargs=True)
    return model


def dtype_counts(model):
    """Count floating state tensors and elements, including alias occurrences."""
    result = {'backbone': {}, 'protected': {}}
    kernel_prefixes = tuple(name + '.' for name in protected_kernel_modules(model))
    state = list(model.named_parameters(remove_duplicate=False)) + list(model.named_buffers(remove_duplicate=False))
    for name, tensor in state:
        if not tensor.is_floating_point():
            continue
        group = ('protected' if '.' not in name or name.split('.')[0] in PROTECTED
                 or name.startswith(kernel_prefixes) else 'backbone')
        row = result[group].setdefault(str(tensor.dtype), {'tensors': 0, 'elements': 0})
        row['tensors'] += 1
        row['elements'] += tensor.numel()
    return result


def assert_mixed(model):
    counts = dtype_counts(model)
    for group, dtype in (('backbone', 'torch.float32'), ('protected', 'torch.float64')):
        if set(counts[group]) - {dtype}:
            raise ValueError(f'mixed precision invariant failed: {group} requires {dtype}; got {counts[group]}')
    for name, module in protected_kernel_modules(model).items():
        if module.dtype != torch.float32:
            raise ValueError(f'mixed precision invariant failed: {name} requires torch.float32 output')
    return counts


def mixed_boundaries(model):
    for name, child in model.named_children():
        if name in PROTECTED:
            continue
        targets = list(child) if isinstance(child, torch.nn.ModuleList) else [child]
        for target in targets:
            if not any(h is _float_boundary for h in target._forward_pre_hooks.values()):
                target.register_forward_pre_hook(_float_boundary, with_kwargs=True)
    return protect_boundaries(model)


def normalize_mixed(model):
    """Every mixed checkpoint has the same policy, independent of storage dtype."""
    for name, child in model.named_children():
        child.double() if name in PROTECTED else child.float()
    for parameter in model.parameters(recurse=False):
        if parameter.is_floating_point():
            parameter.data = parameter.data.double()
    for name, value in model.named_buffers(recurse=False):
        if value.is_floating_point():
            setattr(model, name, value.double())
    fp64_readouts(model)
    mixed_boundaries(model)
    assert_mixed(model)
    return model


def normalize_fp32(model):
    """Experimental FP32 network, independent of checkpoint dtype/hooks."""
    from erstream.compat import mixed_precision as legacy
    hooks = {_double_inputs, _double_boundary, _float_boundary,
             legacy._double_inputs, legacy._backbone_inputs}
    for module in model.modules():
        for key, hook in list(module._forward_pre_hooks.items()):
            if hook in hooks:
                del module._forward_pre_hooks[key]
                module._forward_pre_hooks_with_kwargs.pop(key, None)
    # Preserve FP64 electrostatic constants without a rounding round trip.
    for name, child in model.named_children():
        if name != 'long_range_energy':
            child.float()
    for parameter in model.parameters(recurse=False):
        if parameter.is_floating_point():
            parameter.data = parameter.data.float()
    for name, value in model.named_buffers(recurse=False):
        if value.is_floating_point():
            setattr(model, name, value.float())
    term = getattr(model, 'long_range_energy', None)
    if term is not None:
        term.double()
    for name, child in model.named_children():
        if name == 'long_range_energy':
            continue
        targets = list(child) if isinstance(child, torch.nn.ModuleList) else [child]
        for target in targets:
            target.register_forward_pre_hook(_float_boundary, with_kwargs=True)
    assert_fp32(model)
    return model


def assert_fp32(model):
    """Audit the entire network without relaxing assert_mixed."""
    state = list(model.named_parameters(remove_duplicate=False)) + list(model.named_buffers(remove_duplicate=False))
    for name, tensor in state:
        expected = torch.float64 if name.startswith('long_range_energy.') else torch.float32
        if tensor.is_floating_point() and tensor.dtype != expected:
            raise ValueError(f'fp32 precision invariant failed: {name} requires {expected}; got {tensor.dtype}')
    return dtype_counts(model)


@contextlib.contextmanager
def fp64_clebsch_gordan():
    """Compute MACE's cuEquivariance Clebsch-Gordan coefficients in FP64, whatever the default dtype.

    e3nn rounds them to the default dtype, and cuEquivariance caches the constants derived from them for the
    whole process without a dtype key. Converting a mixed model would otherwise leave FP32-rounded constants
    for later FP64 models.
    """
    from mace.tools.cg import O3_e3nn
    original = O3_e3nn.__dict__.get('clebsch_gordan')
    if original is None:  # cuEquivariance is not installed
        yield
        return

    def clebsch_gordan(cls, *reps):
        dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        try:
            return original.__func__(cls, *reps)
        finally:
            torch.set_default_dtype(dtype)

    O3_e3nn.clebsch_gordan = classmethod(clebsch_gordan)
    try:
        yield
    finally:
        O3_e3nn.clebsch_gordan = original
