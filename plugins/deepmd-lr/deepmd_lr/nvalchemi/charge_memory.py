# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Experimental, first-order charge-head memory schedules for fixed-weight MD.

Raw charges are atom-local scalar functions of descriptor rows. Their input
Jacobians can be computed in tiles before PME, retaining one row per atom instead
of hidden activations. Global projection/filtering/PME and their cotangents remain
in the evaluator. No model weights or numerical precision are changed.
"""

from contextlib import contextmanager
from types import MethodType

import torch
from torch.autograd.function import once_differentiable


@contextmanager
def frozen_charge_parameters(model):
    """Disable unnecessary parameter-gradient saves, preserving input gradients.

    Requires exclusive ownership of an eval-mode LR model. Restore every original
    gradient flag on normal exit or failure. This is not torch.inference_mode:
    coordinate/descriptor derivatives are still required for forces.
    """
    if model.training or not getattr(model, "has_long_range", False):
        raise ValueError("frozen charge parameters require an eval-mode LR model")
    fit = model.charge_fitting
    if fit.training:
        raise ValueError("charge fitting must be in eval mode")
    flags = [(parameter, parameter.requires_grad) for parameter in fit.parameters()]
    try:
        for parameter, _ in flags:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, requires_grad in flags:
            parameter.requires_grad_(requires_grad)


class _ChargeInputVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, descriptor, atype, original, tile):
        derivative = torch.empty_like(descriptor)
        charge = None
        for start in range(0, descriptor.shape[0], tile):
            stop = min(start + tile, descriptor.shape[0])
            with torch.enable_grad():
                local = descriptor[start:stop].detach().requires_grad_(True)
                value = original(local, atype[start:stop])["charge"]
                if value.shape != (stop - start, 1):
                    raise ValueError("tiled charge schedule requires a scalar per node")
                (gradient,) = torch.autograd.grad(value.sum(), local)
            if charge is None:
                charge = value.new_empty((descriptor.shape[0], 1))
            charge[start:stop].copy_(value.detach())
            derivative[start:stop].copy_(gradient)
            del local, value, gradient
        ctx.save_for_backward(derivative)
        return charge

    @staticmethod
    @once_differentiable
    def backward(ctx, cotangent):
        (derivative,) = ctx.saved_tensors
        return (
            derivative * cotangent.to(derivative.dtype).reshape(-1, 1),
            None,
            None,
            None,
        )


@contextmanager
def tiled_charge_fitting(model, *, tile=65536):
    """Retain dq/dD instead of the charge MLP graph until the global LR VJP.

    Opt-in first-order inference only; Born/field and higher derivatives are not
    qualified. The exact built-in invariant charge class is required: an arbitrary
    custom head could couple different atoms or use rotational features.
    """
    from deepmd_lr.fitting.charge import ChargeFittingNet

    fit = model.charge_fitting
    if type(fit) is not ChargeFittingNet or fit.dim_out != 1:
        raise ValueError(
            "tiled charge fitting requires the built-in scalar charge head"
        )
    if tile < 1:
        raise ValueError("tile must be positive")
    if fit.numb_fparam or fit.numb_aparam or fit.dim_case_embd:
        raise ValueError(
            "conditional fitting parameters are not supported by this schedule"
        )
    if getattr(model, "compute_born", False):
        raise ValueError(
            "tiled charge fitting is not qualified for Born/field execution"
        )
    previous_marker = object()
    previous = fit.__dict__.get("call_graph", previous_marker)
    original = fit.call_graph

    def call_graph(
        self, descriptor, atype, gr=None, g2=None, h2=None, fparam=None, aparam=None
    ):
        if self.training:
            raise ValueError("tiled charge fitting cannot be used for training")
        if fparam is not None or aparam is not None:
            raise ValueError("conditional parameters are not supported")
        # ChargeFittingNet is invariant and its implementation ignores gr/g2/h2.
        if descriptor.shape[0] == 0:
            return original(descriptor, atype, gr=gr, g2=g2, h2=h2)
        return {"charge": _ChargeInputVJP.apply(descriptor, atype, original, tile)}

    with frozen_charge_parameters(model):
        fit.call_graph = MethodType(call_graph, fit)
        try:
            yield
        finally:
            if previous is previous_marker:
                del fit.call_graph
            else:
                fit.call_graph = previous
