# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Fused mixed radial interpolation; imported only for CUDA mixed evaluation.

Explicit RN, no FTZ DD32.
Coordinates use FP64 per row. Coefficients arrive pre-split into FP32 high and
low tables (split once per table, the same RN split as before), so per-element
arithmetic is FP32 except the FP64 contraction of a VJP. No E*W coefficient
gather, coordinate workspace or derivative buffer is materialized.
"""
from contextlib import nullcontext
import os

import torch
import triton
import triton.language as tl

# Device assertions/unoptimized code only when explicitly requested.
_TRITON_DEBUG = os.environ.get('ERS_TRITON_DEBUG', '0') == '1'


@triton.jit
def _add(a, b):
    return tl.inline_asm_elementwise('add.rn.f32 $0, $1, $2;', '=f,f,f', [a, b],
                                     dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _sub(a, b):
    return tl.inline_asm_elementwise('sub.rn.f32 $0, $1, $2;', '=f,f,f', [a, b],
                                     dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _mul(a, b):
    return tl.inline_asm_elementwise('mul.rn.f32 $0, $1, $2;', '=f,f,f', [a, b],
                                     dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _fma(a, b, c):
    return tl.inline_asm_elementwise('fma.rn.f32 $0, $1, $2, $3;', '=f,f,f,f', [a, b, c],
                                     dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _two_sum(a, b):
    s = _add(a, b)
    bb = _sub(s, a)
    return s, _add(_sub(a, _sub(s, bb)), _sub(b, bb))


@triton.jit
def _dd_add(ah, al, bh, bl):
    s, e = _two_sum(ah, bh)
    return _two_sum(s, _add(e, _add(al, bl)))


@triton.jit
def _dd_mul(ah, al, bh, bl):
    p = _mul(ah, bh)
    e = _fma(ah, bh, -p)
    e = _fma(ah, bl, e)
    e = _fma(al, bh, e)
    e = _fma(al, bl, e)
    return _two_sum(p, e)


@triton.jit
def _split(value):
    high = value.to(tl.float32)
    return high, (value - high.to(tl.float64)).to(tl.float32)


@triton.jit(do_not_specialize=['N'], do_not_specialize_on_alignment=['N'])
def _lookup(R, CH, CL, G, OUT, N, RS: tl.constexpr, GS0: tl.constexpr, GS1: tl.constexpr,
            K: tl.constexpr, W: tl.constexpr, LO: tl.constexpr, HI: tl.constexpr,
            H: tl.constexpr, ORDER: tl.constexpr, REDUCE: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
    """ORDER-th radial derivative of every column; REDUCE contracts it with G per row."""
    rows = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    cols = tl.arange(0, BC)
    # Int64 addresses also support runtime edge extents beyond signed int32.
    rows64 = rows.to(tl.int64)
    r = tl.load(R + rows64 * RS, rows < N, other=LO).to(tl.float64)
    if ORDER == 0:
        valid = (r == r) & (tl.abs(r) < float('inf')) & (r >= LO)
        tl.device_assert((rows >= N) | valid, 'radial: finite radius >= table lo required')
        # Sanitize even on a failing lane so no table access can be out of bounds.
        r = tl.where(valid, r, tl.full((), LO, tl.float64))
    u = (tl.minimum(r, tl.full((), HI, tl.float64)) - tl.full((), LO, tl.float64)) / tl.full((), H, tl.float64)
    index = tl.minimum(tl.maximum(tl.floor(u), 0.), tl.full((), K - 1, tl.float64)).to(tl.int64)
    th, low = _split(u - index.to(tl.float64))
    th, low = th[:, None], low[:, None]
    mask = (rows[:, None] < N) & (cols[None, :] < W)
    p = index[:, None] * (6 * W) + cols[None, :]
    ch, cl = tl.load(CH + p + 5 * W, mask, other=0), tl.load(CL + p + 5 * W, mask, other=0)
    # d^k/dt^k t^j = j!/(j-k)! t^(j-k): exact small integer factors in FP32.
    if ORDER == 1:
        vh, vl = _dd_mul(ch, cl, tl.full((), 5, tl.float32), tl.full((), 0, tl.float32))
    elif ORDER == 2:
        vh, vl = _dd_mul(ch, cl, tl.full((), 20, tl.float32), tl.full((), 0, tl.float32))
    else:
        vh, vl = ch, cl
    for j in tl.static_range(4, ORDER - 1, -1):
        ch, cl = tl.load(CH + p + j * W, mask, other=0), tl.load(CL + p + j * W, mask, other=0)
        if ORDER == 1:
            ch, cl = _dd_mul(ch, cl, tl.full((), j, tl.float32), tl.full((), 0, tl.float32))
        elif ORDER == 2:
            ch, cl = _dd_mul(ch, cl, tl.full((), j * (j - 1), tl.float32), tl.full((), 0, tl.float32))
        vh, vl = _dd_mul(vh, vl, th, low)
        vh, vl = _dd_add(vh, vl, ch, cl)
    if ORDER == 1:
        sh, sl = _split(tl.full((), 1. / H, tl.float64))
        vh, vl = _dd_mul(vh, vl, sh, sl)
    elif ORDER == 2:
        sh, sl = _split(tl.full((), 1. / (H * H), tl.float64))
        vh, vl = _dd_mul(vh, vl, sh, sl)
    inside = (r < HI)[:, None]
    if REDUCE:
        value = tl.where(inside, vh.to(tl.float64) + vl.to(tl.float64), 0.)
        g = tl.load(G + rows64[:, None] * GS0 + cols[None, :] * GS1, mask, other=0).to(tl.float64)
        result = tl.sum(value * g, 1)
        tl.store(OUT + rows64, result, rows < N)
    else:
        # One RN rounding of the exact DD sum: the FP32 value of vh + vl in FP64.
        value = tl.where(inside, _add(vh, vl), 0.)
        tl.store(OUT + rows64[:, None] * W + cols[None, :], value, mask)


_WARMED = set()


def split(coefficients):
    """FP32 (high, low) tables: high = RN32(c), low = RN32(c - high)."""
    high = coefficients.float()
    return high.contiguous(), (coefficients - high.double()).float().contiguous()


def evaluate(radius, table, lo, hi, h, output, gradient=None, order=None):
    """Exactly one launch, zero launches for empty edges.

    Default: values (no ``gradient``) or the first-derivative VJP (``gradient``).
    ``order=1`` without ``gradient`` writes every column's first derivative;
    ``order=2`` with ``gradient`` writes the second-derivative VJP.
    ``table`` is the (high, low) pair from :func:`split`.
    """
    high, low = table
    if not len(radius):
        return output
    reduce = gradient is not None
    order = (1 if reduce else 0) if order is None else order
    if order not in (0, 1, 2) or (order == 0 and reduce):
        raise ValueError('radial: derivative order 0, 1 or 2 required')
    strides = gradient.stride() if reduce else (0, 0)
    signature = (radius.device, radius.dtype, tuple(radius.shape), tuple(radius.stride()),
                 tuple(high.shape), high.dtype, strides,
                 None if gradient is None else gradient.dtype, output.dtype, lo, hi, h, order)
    capturing = torch.cuda.is_current_stream_capturing()
    if capturing and signature not in _WARMED:
        raise RuntimeError('ERS_CUDA_GRAPHS: radial Triton signature was not warmed before capture')
    # Triton launches on the current device; follow the inputs instead.
    with torch.cuda.device(radius.device) if radius.is_cuda else nullcontext():
        _lookup[(triton.cdiv(len(radius), 4),)](
            radius, high, low, gradient if reduce else radius, output, len(radius), radius.stride(0),
            *strides, len(high), high.shape[2], lo, hi, h, order, reduce,
            4, triton.next_power_of_2(high.shape[2]), num_warps=4,
            enable_fp_fusion=False, enable_reflect_ftz=False, debug=_TRITON_DEBUG)
    if not capturing:
        _WARMED.add(signature)
    return output
