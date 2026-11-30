# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Metadata-only cache partitions for the existing compiled affine kernel.

Integration adapter, not a new arithmetic schedule. Dynamo guards singleton
strides exactly even though they do not affect addresses. Separate these
layouts without storing tensor extent values, changing views, resetting
compiler caches or raising the process-wide recompile limit. Singleton strides
are retained exactly and can depend on the view that produced the tensor.
"""
import torch


def affine_layout(*tensors):
    layouts = []
    for tensor in tensors:
        strides = tensor.stride()
        layouts.append((
            tuple(size == 1 for size in tensor.shape),
            tuple(stride if size == 1 or stride in (0, 1) else None
                  for size, stride in zip(tensor.shape, strides)),
            tuple(sorted(range(tensor.ndim), key=lambda axis: (strides[axis], axis))),
            str(torch._C._dispatch_keys(tensor)),
        ))
    return (*layouts, torch.is_inference_mode_enabled())
