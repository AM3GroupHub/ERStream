# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Experimental inference-only CSR assembly without full FP64 edge copies.

Input values retain their stored precision, while products and reductions are
FP64. One frame only; no atom virials, spin outputs or higher derivatives.
The existing assembly remains the default until full-evaluator qualification.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _force(G, Mask, DO, DR, SO, SR, F, B: tl.constexpr):
    node = tl.program_id(0)
    lane = tl.arange(0, B)
    fx = tl.full((B,), 0, tl.float64)
    fy = tl.full((B,), 0, tl.float64)
    fz = tl.full((B,), 0, tl.float64)
    ds, de = tl.load(DR + node), tl.load(DR + node + 1)
    for start in range(ds, de, B):
        valid = start + lane < de
        edge = tl.load(DO + start + lane, valid, 0).to(tl.int64)
        valid = valid & tl.load(Mask + edge, valid, False)
        fx += tl.load(G + 3 * edge, valid, 0).to(tl.float64)
        fy += tl.load(G + 3 * edge + 1, valid, 0).to(tl.float64)
        fz += tl.load(G + 3 * edge + 2, valid, 0).to(tl.float64)
    ss, se = tl.load(SR + node), tl.load(SR + node + 1)
    for start in range(ss, se, B):
        valid = start + lane < se
        edge = tl.load(SO + start + lane, valid, 0).to(tl.int64)
        valid = valid & tl.load(Mask + edge, valid, False)
        fx -= tl.load(G + 3 * edge, valid, 0).to(tl.float64)
        fy -= tl.load(G + 3 * edge + 1, valid, 0).to(tl.float64)
        fz -= tl.load(G + 3 * edge + 2, valid, 0).to(tl.float64)
    tl.store(F + 3 * node, tl.sum(fx, 0))
    tl.store(F + 3 * node + 1, tl.sum(fy, 0))
    tl.store(F + 3 * node + 2, tl.sum(fz, 0))


@triton.jit
def _virial(G, R, Mask, V, E: tl.constexpr, B: tl.constexpr):
    block = tl.program_id(0)
    # Three Cartesian components can overflow int32 before the edge count
    # itself does. Promote before multiplying; keep the existing small-graph
    # specialization unchanged.
    if E > 2147483647 // 3:
        block = block.to(tl.int64)
    edge = block * B + tl.arange(0, B)
    valid = (edge < E) & tl.load(Mask + edge, edge < E, False)
    gx = tl.load(G + edge * 3, valid, 0).to(tl.float64)
    gy = tl.load(G + edge * 3 + 1, valid, 0).to(tl.float64)
    gz = tl.load(G + edge * 3 + 2, valid, 0).to(tl.float64)
    rx = tl.load(R + edge * 3, valid, 0).to(tl.float64)
    ry = tl.load(R + edge * 3 + 1, valid, 0).to(tl.float64)
    rz = tl.load(R + edge * 3 + 2, valid, 0).to(tl.float64)
    tl.store(V + block * 9 + 0, -tl.sum(gx * rx, 0))
    tl.store(V + block * 9 + 1, -tl.sum(gx * ry, 0))
    tl.store(V + block * 9 + 2, -tl.sum(gx * rz, 0))
    tl.store(V + block * 9 + 3, -tl.sum(gy * rx, 0))
    tl.store(V + block * 9 + 4, -tl.sum(gy * ry, 0))
    tl.store(V + block * 9 + 5, -tl.sum(gy * rz, 0))
    tl.store(V + block * 9 + 6, -tl.sum(gz * rx, 0))
    tl.store(V + block * 9 + 7, -tl.sum(gz * ry, 0))
    tl.store(V + block * 9 + 8, -tl.sum(gz * rz, 0))


def assemble_fp64(
    g,
    vectors,
    mask,
    destination_order,
    destination_row_ptr,
    source_order,
    source_row_ptr,
    node_capacity,
):
    """Assemble one graph; masked padding contributes neither force nor virial."""
    inputs = (
        g,
        vectors,
        mask,
        destination_order,
        destination_row_ptr,
        source_order,
        source_row_ptr,
    )
    if not all(
        t.is_cuda and t.device == g.device and t.is_contiguous() for t in inputs
    ):
        raise ValueError("assembly requires contiguous tensors on one CUDA device")
    if g.dtype not in (torch.float32, torch.float64) or vectors.dtype != g.dtype:
        raise ValueError("assembly supports matching FP32 or FP64 edge inputs")
    if g.shape != vectors.shape or g.ndim != 2 or g.shape[1] != 3:
        raise ValueError("edge inputs must have matching (E, 3) shape")
    if mask.dtype != torch.bool or mask.shape != (g.shape[0],):
        raise ValueError("an explicit boolean edge mask is required")
    if any(t.dtype not in (torch.int32, torch.int64) for t in inputs[3:]):
        raise ValueError("CSR indices must be int32 or int64")
    if any(
        t.numel() != node_capacity + 1 for t in (destination_row_ptr, source_row_ptr)
    ):
        raise ValueError("CSR rows must cover every node")
    force = torch.empty((node_capacity, 3), dtype=torch.float64, device=g.device)
    blocks = triton.cdiv(g.shape[0], 256)
    with torch.cuda.device(g.device):
        if node_capacity:
            _force[(node_capacity,)](
                g,
                mask,
                destination_order,
                destination_row_ptr,
                source_order,
                source_row_ptr,
                force,
                B=32,
                num_warps=1,
                enable_fp_fusion=False,
            )
        partial = torch.empty((blocks, 9), dtype=torch.float64, device=g.device)
        if blocks:
            _virial[(blocks,)](
                g,
                vectors,
                mask,
                partial,
                g.shape[0],
                B=256,
                num_warps=4,
                enable_fp_fusion=False,
            )
        virial = partial.sum(0).reshape(1, 3, 3)
    return force, virial
