# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Scoped, fixed-weight BEC inference without disabling coordinate gradients."""

from contextlib import contextmanager

from deepmd_lr.nvalchemi.compiler import compiled_charge_fitting


@contextmanager
def compiled_bec_inference(model):
    """Freeze weight-gradient saves and retain the charge graph for two VJPs.

    Keep open throughout the evaluator lifetime. The caller exclusively owns the
    eval-mode model and compiler configuration for this scope. Restore parameter
    flags and patched methods even on failure. Compression, PME, precision and
    physical outputs are unchanged; this is not a training or field-MD interface.
    """
    if model.training or not getattr(model, "has_long_range", False):
        raise ValueError("BEC inference requires an eval-mode LR model")
    flags = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
    try:
        for parameter, _ in flags:
            parameter.requires_grad_(False)
        with compiled_charge_fitting(model, retain_graph=True):
            yield
    finally:
        for parameter, flag in flags:
            parameter.requires_grad_(flag)
