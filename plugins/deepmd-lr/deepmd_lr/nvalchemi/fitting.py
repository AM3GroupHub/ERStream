# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Bound energy-head workspace while preserving the shared charge descriptor.

An atomic scalar fitting head has an independent input Jacobian per atom.
Compute it together with energy in bounded tiles, retaining only dE/dD until
the joint SR/LR reverse pass. No weight derivatives or second derivatives are
provided; this is explicitly an MD inference schedule.
"""

from contextlib import contextmanager
from types import MethodType

import torch
from torch.autograd.function import once_differentiable


class _EnergyInputVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, descriptor, atype, fitting):
        from deepmd.kernels.cuda.graph_fitting import energy_and_input_gradient

        # The upstream fused operator overwrites its descriptor. The charge
        # branch still needs the original values, so never give it that storage.
        workspace = descriptor.to(torch.float32).clone(
            memory_format=torch.contiguous_format
        )
        energy, derivative = energy_and_input_gradient(
            fitting,
            workspace,
            atype.contiguous(),
            workspace.new_ones((workspace.shape[0],), dtype=torch.float64),
            fitting.bias_atom_e.to(torch.float64).reshape(-1, 1)[:, 0].contiguous(),
        )
        ctx.save_for_backward(derivative)
        ctx.input_dtype = descriptor.dtype
        return energy

    @staticmethod
    @once_differentiable
    def backward(ctx, energy_cotangent):
        (derivative,) = ctx.saved_tensors
        return (
            (derivative * energy_cotangent.to(derivative.dtype).reshape(-1, 1)).to(
                ctx.input_dtype
            ),
            None,
            None,
        )


@contextmanager
def tiled_energy_fitting(atomic_model):
    """Temporarily schedule an eligible energy fitting head's first derivative.

    The LR backbone capture already requires exclusive use of this model during
    evaluation. Restore the exact instance method state, even after failure.
    All output statistics, ownership and virtual-atom masks stay in the atomic
    model; their eventual cotangents multiply the stored per-atom derivative.
    """
    from deepmd.kernels.cuda.graph_fitting import fitting_eligible, op_available

    fit = atomic_model.fitting_net
    if fit.training or not op_available() or not fitting_eligible(fit):
        yield
        return
    original = fit.call_graph
    sentinel = object()
    previous = fit.__dict__.get("call_graph", sentinel)

    def call_graph(
        self, descriptor, atype, gr=None, g2=None, h2=None, fparam=None, aparam=None
    ):
        if fparam is not None or aparam is not None or descriptor.device.type != "cuda":
            return original(
                descriptor, atype, gr=gr, g2=g2, h2=h2, fparam=fparam, aparam=aparam
            )
        return {self.var_name: _EnergyInputVJP.apply(descriptor, atype, self)}

    fit.call_graph = MethodType(call_graph, fit)
    try:
        yield
    finally:
        if previous is sentinel:
            del fit.call_graph
        else:
            fit.call_graph = previous
