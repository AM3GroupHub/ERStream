# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Snapshot graph metadata into finite, immutable Python primitive keys.

New cache hardening, not adapted graph arithmetic. CPU scalar values are read
only during eager preparation; CUDA scalar reads are explicitly refused.
"""
import math

import numpy as np
import torch


def canonical(value):
    if value is None:
        return None
    if isinstance(value, tuple):
        return tuple(canonical(part) for part in value)
    if isinstance(value, torch.Tensor):
        if value.device.type != 'cpu' or value.ndim != 0:
            raise RuntimeError('ERS_CUDA_GRAPHS: key tensor must be a CPU scalar')
        return canonical(value.item())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer, torch.SymInt)):
        return int(value)
    if isinstance(value, (float, np.floating, torch.SymFloat)):
        result = float(value)
        if not math.isfinite(result):
            raise RuntimeError('ERS_CUDA_GRAPHS: key floats must be finite (no NaN/Inf)')
        return result
    if isinstance(value, str):
        return str(value)
    if isinstance(value, torch.dtype):
        return str(value)
    if isinstance(value, torch.device):
        if value.type == 'cuda' and value.index is None:
            raise RuntimeError('ERS_CUDA_GRAPHS: key CUDA device must have an explicit index')
        return canonical((value.type, value.index))
    raise RuntimeError(f'ERS_CUDA_GRAPHS: unsupported key component type {type(value).__name__}')


def assert_primitives(value):
    """Use explicit checks so the construction assertion survives python -O."""
    if type(value) is tuple:
        for part in value:
            assert_primitives(part)
    elif type(value) not in (type(None), bool, int, float, str):
        raise AssertionError('ERS_CUDA_GRAPHS: key must contain only Python primitives')
    elif type(value) is float and not math.isfinite(value):
        raise AssertionError('ERS_CUDA_GRAPHS: key float must be finite')


def canonical_key(parts):
    result = canonical(parts)
    if type(result) is not tuple:
        raise RuntimeError('ERS_CUDA_GRAPHS: cache key must be a tuple')
    assert_primitives(result)
    return result
