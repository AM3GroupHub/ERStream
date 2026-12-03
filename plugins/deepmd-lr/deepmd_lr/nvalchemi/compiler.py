# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Opt-in regional compilation of a frozen charge head for MD inference.

The enclosing SR/LR graph, PME, charge projection, and derivative assembly stay
unchanged. This context requires exclusive ownership of the model and is not a
training interface. Compilation failures are exposed, never silently ignored.
"""

from contextlib import ExitStack, contextmanager
from types import MethodType

import torch


@contextmanager
def compiled_charge_fitting(model, *, dynamic=True, retain_graph=False):
    """Compile charge forward/input-VJP; restore methods and gradient flags.

    Keep the context open for the whole evaluator lifetime, including backward.
    Set retain_graph=True for BEC's two first-order VJPs. This does not
    provide higher derivatives or qualify external-field physics.
    Construct it separately for each device replica. AOTAutograd's compiled
    backward does not provide a general higher-derivative/training contract.
    """
    if model.training or not getattr(model, "has_long_range", False):
        raise ValueError("charge compilation requires an eval-mode LR model")
    fit = model.charge_fitting
    if fit.training:
        raise ValueError("charge fitting must be in eval mode")
    if getattr(model, "compute_born", False) and not retain_graph:
        raise ValueError(
            "Born execution requires retain_graph=True for charge compilation"
        )
    sentinel = object()
    previous = fit.__dict__.get("call_graph", sentinel)
    original = fit.call_graph
    gradient_flags = [(param, param.requires_grad) for param in fit.parameters()]
    installed = False
    stack = ExitStack()
    try:
        if retain_graph:
            # AOTAutograd buffer donation is incompatible with the second VJP.
            # Keep this context alive through forward AND both backward calls.
            import torch._functorch.config as functorch_config

            stack.enter_context(functorch_config.patch(donated_buffer=False))
        for param, _ in gradient_flags:
            param.requires_grad_(False)
        compiled = torch.compile(
            original,
            backend="inductor",
            fullgraph=True,
            dynamic=dynamic,
            mode="max-autotune-no-cudagraphs",
        )

        def call_graph(
            self, descriptor, atype, gr=None, g2=None, h2=None, fparam=None, aparam=None
        ):
            if self.training:
                raise ValueError("compiled charge fitting cannot be used for training")
            return compiled(
                descriptor, atype, gr=gr, g2=g2, h2=h2, fparam=fparam, aparam=aparam
            )

        fit.call_graph = MethodType(call_graph, fit)
        installed = True
        yield
    finally:
        if installed:
            if previous is sentinel:
                del fit.call_graph
            else:
                fit.call_graph = previous
        for param, flag in gradient_flags:
            param.requires_grad_(flag)
        stack.close()
