# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Exact FP64 erf(alpha r)/r target x source sums (atoms outside the mesh box)."""
import threading

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _pair_kernel(R, Q, TGT, SRC, PHI, FORCE, NS, ALPHA: tl.constexpr, COULOMB: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0)
    i = tl.load(TGT + t)
    rx = tl.load(R + 3 * i); ry = tl.load(R + 3 * i + 1); rz = tl.load(R + 3 * i + 2)
    qi = tl.load(Q + i)
    alpha = tl.full((), ALPHA, tl.float64)
    two_over_sqrtpi = tl.full((), 1.1283791670955126, tl.float64)
    phi = tl.full((), 0., tl.float64)
    fx = tl.full((), 0., tl.float64); fy = fx; fz = fx
    lane = tl.arange(0, BLOCK)
    for base in range(0, NS, BLOCK):
        slot = base + lane
        valid = slot < NS
        j = tl.load(SRC + slot, mask=valid, other=0)
        dx = rx - tl.load(R + 3 * j, mask=valid, other=0.)
        dy = ry - tl.load(R + 3 * j + 1, mask=valid, other=0.)
        dz = rz - tl.load(R + 3 * j + 2, mask=valid, other=0.)
        r2 = dx * dx + dy * dy + dz * dz
        keep = valid & (j != i)
        safe = tl.maximum(r2, tl.full((), 1.e-12, tl.float64))
        rad = libdevice.sqrt(safe)
        value = libdevice.erf(alpha * rad) / rad
        slope = (two_over_sqrtpi * alpha * libdevice.exp(-alpha * alpha * safe) - value) / safe
        # stable series for alpha^2 r^2 < 1e-4 (same coefficients as split.gaussian_kernel)
        y = tl.minimum(alpha * alpha * r2, tl.full((), 1.e-4, tl.float64))
        sv = two_over_sqrtpi * alpha * (1 - y / 3 + y * y / 10 - y * y * y / 42 + y * y * y * y / 216)
        sd = two_over_sqrtpi * alpha * alpha * alpha * (-2. / 3 + 2 * y / 5 - y * y / 7 + y * y * y / 27)
        small = alpha * alpha * r2 < tl.full((), 1.e-4, tl.float64)
        value = tl.where(small, sv, value)
        slope = tl.where(small, sd, slope)
        qj = tl.load(Q + j, mask=keep, other=0.)
        value = tl.where(keep, value, 0.)
        slope = tl.where(keep, slope, 0.)
        phi += tl.sum(qj * value, 0)
        factor = -qi * qj * slope
        fx += tl.sum(factor * dx, 0); fy += tl.sum(factor * dy, 0); fz += tl.sum(factor * dz, 0)
    tl.store(PHI + t, COULOMB * phi)
    tl.store(FORCE + 3 * t, COULOMB * fx); tl.store(FORCE + 3 * t + 1, COULOMB * fy); tl.store(FORCE + 3 * t + 2, COULOMB * fz)


#: Triton JIT compile/cache writes are not thread-safe; launches from several threads (one per GPU) take this lock.
_LAUNCH_LOCK = threading.Lock()


@torch.no_grad()
def pair_sum(r, q, targets, sources, alpha, coulomb, block=256):
    r, q = r.contiguous(), q.contiguous()
    targets, sources = targets.contiguous(), sources.contiguous()
    phi = torch.empty(len(targets), dtype=q.dtype, device=q.device)
    force = torch.empty(len(targets), 3, dtype=r.dtype, device=r.device)
    with _LAUNCH_LOCK, torch.cuda.device(r.device):
        _pair_kernel[(len(targets),)](r, q, targets, sources, phi, force, len(sources), float(alpha), float(coulomb),
                                      block, enable_fp_fusion=False, num_warps=4)
    return phi, force
