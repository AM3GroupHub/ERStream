# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Opt-in FP32 backbone with FP64 E/q readouts and scalar arithmetic.

Labels and model construction use default float64. Only backbone modules and
forward graph inputs are cast to float32. Saved readout weights remain float64.
Hooks are module-level functions so saved models reload without a CLI wrapper.
"""
from __future__ import annotations
import torch


def _double_inputs(module, args):
    return tuple(x.to(torch.float64) if torch.is_tensor(x) and x.is_floating_point() else x for x in args)


def _backbone_inputs(module, args, kwargs):
    dtype = next(module.node_embedding.parameters()).dtype
    data = args[0] if args else kwargs['data']
    data = dict(data)
    for key in ['positions', 'node_attrs', 'cell', 'shifts', 'unit_shifts']:
        if key in data and torch.is_tensor(data[key]) and data[key].is_floating_point():
            data[key] = data[key].to(dtype=dtype)
    if args:
        return (data, *args[1:]), kwargs
    return args, {**kwargs, 'data': data}


def _hook(module):
    if not any(f is _double_inputs for f in module._forward_pre_hooks.values()):
        module.register_forward_pre_hook(_double_inputs)


def configure(model):
    if getattr(model, 'cueq_config', None) is not None and getattr(model.cueq_config, 'enabled', False):
        raise ValueError('Mixed readouts are qualified for e3nn only')
    # Do not round readout/constant weights through model.float().
    protected = {'readouts', 'charge_readouts', 'atomic_energies_fn', 'scale_shift', 'long_range_energy'}
    for name, child in model.named_children():
        if name not in protected:
            child.float()
    for name in ['readouts', 'charge_readouts']:
        blocks = getattr(model, name, [])
        for block in blocks:
            block.double(); _hook(block)
    for name in ['atomic_energies_fn', 'scale_shift', 'long_range_energy']:
        if hasattr(model, name):
            child = getattr(model, name); child.double(); _hook(child)
    if not any(f is _backbone_inputs for f in model._forward_pre_hooks.values()):
        model.register_forward_pre_hook(_backbone_inputs, with_kwargs=True)
    model._fp64_readouts = True
    return model


def signature(model):
    return {n: str(p.dtype) for n,p in model.named_parameters()}

