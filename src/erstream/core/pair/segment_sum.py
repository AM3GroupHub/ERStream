# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Stable CSR reductions and their gather transpose; no atomic operations.

This implementation adds fresh outputs, FP32, explicit CPU emulation and differentiability.
Physical-ID assembly explicitly requests stable grouping at topology rebuild;
message aggregation requires already sorted receivers and never sorts silently.
"""
from dataclasses import dataclass
from math import prod

import torch


def _stamp(t):
    return (t.data_ptr(), t._version, tuple(t.shape), t.stride(), t.dtype, t.device)


@dataclass(frozen=True)
class SegmentPlan:
    ids: torch.Tensor
    order: torch.Tensor
    destinations: torch.Tensor
    offsets: torch.Tensor
    full_offsets: torch.Tensor
    rows: int
    stamps: tuple

    def check(self):
        if tuple(_stamp(t) for t in (self.ids, self.order, self.destinations, self.offsets, self.full_offsets)) != self.stamps:
            raise ValueError('segment_sum: immutable CSR plan changed')

    def nbytes(self, *, include_ids=False):
        # Physical ids alias tile.A; int32 edge IDs are widened into new storage.
        return sum(t.numel() * t.element_size() for t in
                   (self.order, self.destinations, self.offsets, self.full_offsets)) + (
                       self.ids.numel() * self.ids.element_size() if include_ids else 0)


def prepare_segments(ids, rows, *, group_physical=False, dense=True):
    if type(rows) is not int or rows < 0 or ids.ndim != 1 or ids.dtype != torch.int64:
        raise ValueError('segment_sum: nonnegative rows and int64 vector receivers required')
    if not ids.is_contiguous():
        raise ValueError('segment_sum: contiguous receivers required')
    if bool(((ids < 0) | (ids >= rows)).any()):
        raise ValueError('segment_sum: receiver outside output rows')
    if not group_physical and bool((ids[1:] < ids[:-1]).any()):
        raise ValueError('segment_sum: sorted receivers required')
    ids = ids.detach()
    order = torch.argsort(ids, stable=True) if group_physical else torch.arange(len(ids), device=ids.device)
    destinations, counts = torch.unique_consecutive(ids[order], return_counts=True)
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    full_offsets = (torch.searchsorted(ids[order], torch.arange(rows + 1, device=ids.device))
                    if dense else ids.new_empty(0))
    ts = (ids, order, destinations, offsets, full_offsets)
    return SegmentPlan(*ts, rows, tuple(_stamp(t) for t in ts))


def filter_segments(plan, keep, *, dense=False):
    """Compact a cutoff mask through a rebuild-time stable order; never re-sort."""
    plan.check()
    if keep.dtype != torch.bool or keep.shape != plan.ids.shape or keep.device != plan.ids.device:
        raise ValueError('segment_sum: boolean candidate-edge cutoff mask required')
    ids = plan.ids[keep]
    compact = keep.to(torch.int64).cumsum(0) - 1
    selected = plan.order[keep[plan.order]]
    order = compact[selected]
    destinations, counts = torch.unique_consecutive(ids[order], return_counts=True)
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    full = (torch.searchsorted(ids[order], torch.arange(plan.rows + 1, device=ids.device))
            if dense else ids.new_empty(0))
    tensors = (ids, order, destinations, offsets, full)
    return SegmentPlan(*tensors, plan.rows, tuple(_stamp(t) for t in tensors))


def _validate(values, plan, dtype):
    if type(plan) is not SegmentPlan:
        raise ValueError('segment_sum: prepared CSR plan required')
    plan.check()
    if values.ndim < 1 or len(values) != len(plan.ids) or not values.is_contiguous():
        raise ValueError('segment_sum: contiguous values with matching edge extent required')
    if values.device != plan.ids.device or values.dtype not in (torch.float32, torch.float64):
        raise ValueError('segment_sum: colocated FP32/FP64 values required')
    if dtype not in (torch.float32, torch.float64) or (values.dtype == torch.float64 and dtype != torch.float64):
        raise ValueError('segment_sum: FP32 or widening FP64 destination required')


def _reference(values, plan, dtype, output=None):
    """Same serial RN additions as the device kernel (including seeded updates)."""
    result = torch.zeros((plan.rows, *values.shape[1:]), dtype=dtype, device=values.device) if output is None else output
    for row, destination in enumerate(plan.destinations.tolist()):
        total = result[destination].clone()
        for slot in range(int(plan.offsets[row]), int(plan.offsets[row + 1])):
            total = total + values[plan.order[slot]].to(dtype)
        result[destination] = total
    return result


def _evaluate(values, plan, dtype, output=None):
    if values.device.type == 'cpu':
        return _reference(values, plan, dtype, output)
    if values.device.type != 'cuda':
        raise ValueError('segment_sum: CPU reference or CUDA required')
    from .segment_triton import evaluate
    return evaluate(values, plan, dtype, output)


class _Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, plan):
        plan.check()
        ctx.plan = plan
        return values[plan.ids]

    @staticmethod
    def backward(ctx, gradient):
        # Double backward also uses our reduction, not indexing's atomic VJP.
        return segment_sum(gradient.contiguous(), ctx.plan), None


class _Segment(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, plan, dtype):
        _validate(values, plan, dtype)
        ctx.plan, ctx.dtype = plan, values.dtype
        return _evaluate(values, plan, dtype)

    @staticmethod
    def backward(ctx, gradient):
        ctx.plan.check()
        # The transpose is a gather in original edge order, including repeated IDs.
        return _Gather.apply(gradient, ctx.plan).to(ctx.dtype), None, None


def segment_sum(values, plan, *, dtype=None):
    """Fresh output, including zero-degree rows; VJP is a gather."""
    if len(plan.full_offsets) != plan.rows + 1:
        raise ValueError('segment_sum: dense CSR offsets required for fresh output')
    return _Segment.apply(values, plan, values.dtype if dtype is None else dtype)


def segment_add_(output, values, plan):
    """Detached seeded assembly, stable within-ID order, untouched empty rows.

    Unlike a sum-then-add, seed each row with its previous value to
    preserve the CPU index_add addition order across tiles and the T/U boundary.
    """
    _validate(values, plan, output.dtype)
    if output.shape != (plan.rows, *values.shape[1:]) or output.device != values.device:
        raise ValueError('segment_sum: destination shape/device mismatch')
    if output.requires_grad or values.requires_grad:
        raise ValueError('segment_sum: detached assembly required')
    if output.ndim > 2 and output.stride()[-1] != 1:
        raise ValueError('segment_sum: dense trailing destination dimensions required')
    width = prod(output.shape[1:])
    expected = tuple(prod(output.shape[i + 1:]) for i in range(1, output.ndim))
    if output.numel() and output.stride()[1:] != expected:
        raise ValueError('segment_sum: dense trailing destination dimensions required')
    if output.numel() and output.stride(0) < width:
        raise ValueError('segment_sum: nonoverlapping destination rows required')
    if output.untyped_storage().data_ptr() == values.untyped_storage().data_ptr():
        raise ValueError('segment_sum: nonaliasing destination required')
    return _evaluate(values, plan, output.dtype, output)
