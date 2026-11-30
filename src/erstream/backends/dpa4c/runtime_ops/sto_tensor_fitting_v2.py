# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Experimental TF32x3 fitting with fused activation-derivative GEMM loads.

Not a promoted runtime. Preserves FP32 storage and FP64 atomic biases/output;
TF32x3 is a different multiplication algorithm, subject to full fidelity gates.
"""

from contextlib import contextmanager
import os

import torch
import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice


@tr.jit
def _gemm(
    A,
    B,
    C,
    PRE,
    BIAS,
    RES,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BS0: tl.constexpr,
    BS1: tl.constexpr,
    ACT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_RES: tl.constexpr,
    DACT_INPUT: tl.constexpr,
    PREC: tl.constexpr,
    BM: tl.constexpr = 32,
    BN: tl.constexpr = 64,
    BK: tl.constexpr = 32,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(tr.cdiv(K, BK)):
        k = start * BK + kk
        aa = tl.load(A + m[:, None] * K + k[None, :], (m[:, None] < M) & (k[None, :] < K), 0)
        if DACT_INPUT:
            derivative = tl.load(PRE + m[:, None] * K + k[None, :],
                                 (m[:, None] < M) & (k[None, :] < K), 0)
            aa = aa * derivative
        bb = tl.load(
            B + k[:, None] * BS0 + n[None, :] * BS1, (k[:, None] < K) & (n[None, :] < N), 0
        )
        acc = tl.dot(aa, bb, acc, input_precision=PREC)
    mask = (m[:, None] < M) & (n[None, :] < N)
    if ACT >= 0:
        if HAS_BIAS:
            acc += tl.load(BIAS + n, n < N, 0)[None, :]
        if ACT == 0:
            acc = libdevice.tanh(acc)
            derivative = 1 - acc * acc
        else:
            sigmoid = 0.5 * (1 + libdevice.tanh(0.5 * acc))
            derivative = sigmoid * (1 + acc * (1 - sigmoid))
            acc = acc * sigmoid
        tl.store(PRE + m[:, None] * N + n[None, :], derivative, mask)
    if HAS_RES:
        acc += tl.load(RES + m[:, None] * N + n[None, :], mask, 0)
    tl.store(C + m[:, None] * N + n[None, :], acc, mask)


@tr.jit
def _head(
    X,
    W,
    B,
    ATYPE,
    ATOM_B,
    SEED,
    E,
    DH,
    N: tl.constexpr,
    H: tl.constexpr,
    HAS_B: tl.constexpr,
    SEED_SCALAR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    h = tl.arange(0, BLOCK)
    w = tl.load(W + h, h < H, 0)
    x = tl.load(X + row * H + h, h < H, 0)
    energy = tl.sum(x * w, 0)
    if HAS_B:
        energy += tl.load(B)
    atom_type = tl.load(ATYPE + row)
    energy64 = energy.to(tl.float64) + tl.load(ATOM_B + atom_type)
    tl.store(E + row, energy64)
    # A one-element seed is broadcast; it is never indexed per row.
    dh = tl.load(SEED + (0 if SEED_SCALAR else row)).to(tl.float32) * w
    tl.store(DH + row * H + h, dh, h < H)


def energy_gradient(fit, descriptor, atype, ownership, atom_bias, precision="tf32x3", packed=None):
    from deepmd.kernels.cuda.graph_fitting import fitting_operator_arguments, node_tile

    net = fitting_operator_arguments(fit)
    bm, bn, bk = tuple(int(x) for x in os.environ.get("STO_TC_TILE", "32,64,32").split(","))
    assert descriptor.dtype == torch.float32 and descriptor.is_contiguous()
    if ownership.numel() not in (1, len(descriptor)):
        raise ValueError("ownership must be scalar or one seed per node")
    scalar_seed = ownership.numel() == 1
    assert all(w.dtype == torch.float32 for w in net.weights)
    if tuple(w.shape[1] for w in net.weights) != (192, 192, 192):
        raise ValueError("fixed fitting experiment requires [192,192,192]")
    transposes = packed if packed is not None else [w.T.contiguous() for w in net.weights]
    stages = int(os.environ.get("STO_TC_STAGES", "2"))
    energy = torch.empty((len(descriptor), 1), device=descriptor.device, dtype=torch.float64)
    with torch.no_grad():
        for start in range(0, len(descriptor), node_tile()):
            x = descriptor[start : start + node_tile()]
            m = len(x)
            cur = x
            pres = []
            for w, b, res in zip(net.weights, net.biases, net.residuals, strict=True):
                n = w.shape[1]
                pre = torch.empty((m, n), device=x.device, dtype=x.dtype)
                out = torch.empty_like(pre)
                _gemm[(tr.cdiv(m, bm), tr.cdiv(n, bn))](
                    cur,
                    w,
                    out,
                    pre,
                    b,
                    cur,
                    m,
                    n,
                    w.shape[0],
                    w.stride(0),
                    w.stride(1),
                    net.activation,
                    b.numel() > 0,
                    bool(res and w.shape[0] == n),
                    False,
                    precision,
                    BM=bm,
                    BN=bn,
                    BK=bk,
                    num_warps=4,
                    num_stages=stages,
                    enable_fp_fusion=False,
                )
                pres.append(pre)
                cur = out
            h = cur.shape[1]
            dh = torch.empty_like(cur)
            _head[(m,)](
                cur,
                net.head_weight,
                net.head_bias,
                atype[start:],
                atom_bias,
                ownership if scalar_seed else ownership[start:],
                energy[start:],
                dh,
                m,
                h,
                net.head_bias.numel() > 0,
                scalar_seed,
                tr.next_power_of_2(h),
                enable_fp_fusion=False,
            )
            for w, b, res, pre, wt in reversed(
                list(zip(net.weights, net.biases, net.residuals, pres, transposes, strict=True))
            ):
                dx = torch.empty((m, w.shape[0]), device=x.device, dtype=x.dtype)
                _gemm[(tr.cdiv(m, bm), tr.cdiv(w.shape[0], bn))](
                    dh,
                    wt,
                    dx,
                    pre,
                    b,
                    dh,
                    m,
                    w.shape[0],
                    w.shape[1],
                    wt.stride(0),
                    wt.stride(1),
                    -1,
                    False,
                    bool(res and w.shape[0] == w.shape[1]),
                    True,
                    precision,
                    BM=bm,
                    BN=bn,
                    BK=bk,
                    num_warps=4,
                    num_stages=stages,
                    enable_fp_fusion=False,
                )
                dh = dx
            x.copy_(dh)
    return energy, descriptor


@contextmanager
def tensor_fitting(precision="tf32x3"):
    from deepmd.kernels.cuda import graph_fitting

    original = graph_fitting.energy_and_input_gradient
    cache = {}
    counts = dict(calls=0, repacks=0)

    def run(fit, *args):
        signature = (id(fit), tuple((p.data_ptr(), p._version) for p in fit.parameters()))
        if signature not in cache:
            cache.clear()
            net = graph_fitting.fitting_operator_arguments(fit)
            packed = [w.T.contiguous() for w in net.weights]
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(args[0].device))
            cache[signature] = (packed, ready)
            counts["repacks"] += 1
        packed, ready = cache[signature]
        torch.cuda.current_stream(args[0].device).wait_event(ready)
        counts["calls"] += 1
        return energy_gradient(fit, *args, precision=precision, packed=packed)

    graph_fitting.energy_and_input_gradient = run
    try:
        yield counts
    finally:
        graph_fitting.energy_and_input_gradient = original
        cache.clear()
