# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""One writer per row/channel; stable serial additions, no degree cap.
"""
from contextlib import nullcontext
from math import prod

import torch
import triton
import triton.language as tl


@triton.jit
def _reduce(OUT, V, ORDER, DEST, OFF, FULL, WIDTH: tl.constexpr,
            STRIDE: tl.constexpr, DOUBLE: tl.constexpr, SEEDED: tl.constexpr,
            BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if SEEDED:
        dest = tl.load(DEST + row)
        begin, end = tl.load(OFF + row), tl.load(OFF + row + 1)
    else:
        dest = row
        begin, end = tl.load(FULL + row), tl.load(FULL + row + 1)
    if DOUBLE:
        total = tl.full((BLOCK,), 0, tl.float64)
    else:
        total = tl.full((BLOCK,), 0, tl.float32)
    if SEEDED:
        total = tl.load(OUT + dest * STRIDE + c, c < WIDTH, other=0).to(total.dtype)
    for slot in range(begin, end):
        edge = tl.load(ORDER + slot)
        value = tl.load(V + edge * WIDTH + c, c < WIDTH, other=0).to(total.dtype)
        total = total + value
    tl.store(OUT + dest * STRIDE + c, total, c < WIDTH)


def evaluate(values, plan, dtype, output):
    """One reduction launch; fresh outputs never require a fill launch."""
    seeded = output is not None
    width = prod(values.shape[1:])
    if not seeded:
        output = torch.empty((plan.rows, *values.shape[1:]), device=values.device, dtype=dtype)
        # Constructed once per active topology, not once per reduction.
        full = plan.full_offsets
    else:
        full = plan.offsets
    rows = len(plan.destinations) if seeded else plan.rows
    if rows and width:
        # Triton launches on the current device; follow the inputs instead.
        with torch.cuda.device(values.device) if values.is_cuda else nullcontext():
            _reduce[(rows, triton.cdiv(width, 32))](output, values, plan.order,
                plan.destinations, plan.offsets, full, width, output.stride(0),
                dtype == torch.float64, seeded, 32, num_warps=1,
                enable_fp_fusion=False, enable_reflect_ftz=False)
    return output
