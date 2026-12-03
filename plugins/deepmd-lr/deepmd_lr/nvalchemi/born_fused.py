# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Inference-only BEC CSR reduction with FP64 products, sums and output.

One warp cooperates on each sparse row. No edge-wise 3x3 tensor, node scatter,
zero-fill or separate diagonal/scaling intermediates are materialized.
"""

import torch
import triton
import triton.language as tl


def compute_born_fused(raw, leaf, graph, charge, scale, block=32):
    """Release the unweighted edge VJP immediately after tensor assembly."""
    (g,) = torch.autograd.grad(raw.sum(), leaf, retain_graph=True)
    return born_fused(g, graph, charge, scale, block)


@triton.jit
def _born_fused(G, R, Mask, DO, DR, SO, SR, Q, Z, Scale: tl.constexpr, B: tl.constexpr):
    node = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, B)
    a00 = tl.full((B,), 0, tl.float64)
    a01 = tl.full((B,), 0, tl.float64)
    a02 = tl.full((B,), 0, tl.float64)
    a10 = tl.full((B,), 0, tl.float64)
    a11 = tl.full((B,), 0, tl.float64)
    a12 = tl.full((B,), 0, tl.float64)
    a20 = tl.full((B,), 0, tl.float64)
    a21 = tl.full((B,), 0, tl.float64)
    a22 = tl.full((B,), 0, tl.float64)
    for side in tl.static_range(2):
        if side == 0:
            start, stop = tl.load(DR + node), tl.load(DR + node + 1)
        else:
            start, stop = tl.load(SR + node), tl.load(SR + node + 1)
        for pos in range(start, stop, B):
            valid = pos + lane < stop
            if side == 0:
                edge = tl.load(DO + pos + lane, valid, 0).to(tl.int64)
            else:
                edge = tl.load(SO + pos + lane, valid, 0).to(tl.int64)
            valid = valid & tl.load(Mask + edge, valid, False)
            rx = tl.load(R + edge * 3, valid, 0).to(tl.float64)
            ry = tl.load(R + edge * 3 + 1, valid, 0).to(tl.float64)
            rz = tl.load(R + edge * 3 + 2, valid, 0).to(tl.float64)
            gx = tl.load(G + edge * 3, valid, 0).to(tl.float64)
            gy = tl.load(G + edge * 3 + 1, valid, 0).to(tl.float64)
            gz = tl.load(G + edge * 3 + 2, valid, 0).to(tl.float64)
            if side == 1:
                gx, gy, gz = -gx, -gy, -gz
            a00 += rx * gx
            a01 += rx * gy
            a02 += rx * gz
            a10 += ry * gx
            a11 += ry * gy
            a12 += ry * gz
            a20 += rz * gx
            a21 += rz * gy
            a22 += rz * gz
    q = tl.load(Q + node).to(tl.float64)
    tl.store(Z + 9 * node, (tl.sum(a00, 0) * 0.5 + q) * Scale)
    tl.store(Z + 9 * node + 1, tl.sum(a01, 0) * 0.5 * Scale)
    tl.store(Z + 9 * node + 2, tl.sum(a02, 0) * 0.5 * Scale)
    tl.store(Z + 9 * node + 3, tl.sum(a10, 0) * 0.5 * Scale)
    tl.store(Z + 9 * node + 4, (tl.sum(a11, 0) * 0.5 + q) * Scale)
    tl.store(Z + 9 * node + 5, tl.sum(a12, 0) * 0.5 * Scale)
    tl.store(Z + 9 * node + 6, tl.sum(a20, 0) * 0.5 * Scale)
    tl.store(Z + 9 * node + 7, tl.sum(a21, 0) * 0.5 * Scale)
    tl.store(Z + 9 * node + 8, (tl.sum(a22, 0) * 0.5 + q) * Scale)


def born_fused(g, graph, charge, scale, block=32):
    """Whole-system CSR only; caller guarantees identity-ordered owned nodes."""
    inputs = (
        g,
        graph.edge_vec,
        graph.edge_mask,
        graph.destination_order,
        graph.destination_row_ptr,
        graph.source_order,
        graph.source_row_ptr,
        charge,
    )
    if not all(
        t.is_cuda and t.device == g.device and t.is_contiguous() for t in inputs
    ):
        raise ValueError("BEC fusion requires contiguous single-device tensors")
    if g.dtype != torch.float32 or graph.edge_vec.dtype != torch.float32:
        raise ValueError("BEC fusion expects FP32 edge inputs")
    if charge.dtype != torch.float64 or block not in (32, 64, 128):
        raise ValueError("BEC fusion requires FP64 charges and a supported row tile")
    n = charge.numel()
    if (
        graph.destination_row_ptr.numel() != n + 1
        or graph.source_row_ptr.numel() != n + 1
    ):
        raise ValueError("BEC rows must cover the whole system")
    out = torch.empty((n, 3, 3), dtype=torch.float64, device=g.device)
    with torch.cuda.device(g.device):
        _born_fused[(n,)](
            *inputs,
            out,
            float(scale),
            B=block,
            num_warps=block // 32,
            enable_fp_fusion=False,
        )
    return out
