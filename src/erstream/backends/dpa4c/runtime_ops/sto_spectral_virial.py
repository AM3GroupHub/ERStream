# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""FP64 spectral virial reduction with bounded block partials.

Retains the upstream RFFT symmetry weights and k=0 convention. Spectrum views
are read with their actual strides; no contiguous full-grid copy is created.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _partial(AR, AI, BR, BI, KV, K2, Alpha, Out,
             NX: tl.constexpr, NY: tl.constexpr, NZH: tl.constexpr, NZ: tl.constexpr,
             A0: tl.constexpr, A1: tl.constexpr, A2: tl.constexpr,
             B0: tl.constexpr, B1: tl.constexpr, B2: tl.constexpr,
             BLOCK: tl.constexpr):
    ids = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    valid = ids < NX*NY*NZH
    iz = ids % NZH
    iy = (ids//NZH) % NY
    ix = ids//(NZH*NY)
    a = ix*A0 + iy*A1 + iz*A2
    b = ix*B0 + iy*B1 + iz*B2
    ar = tl.load(AR+a, valid, 0)
    ai = tl.load(AI+a, valid, 0)
    br = tl.load(BR+b, valid, 0)
    bi = tl.load(BI+b, valid, 0)
    ks = tl.load(K2+ids, valid, 0)
    alpha = tl.load(Alpha)
    weight = tl.where((iz == 0) | ((NZ % 2 == 0) & (iz == NZH-1)), 1., 2.).to(tl.float64)
    energy = weight*(ar*br + ai*bi)
    energy = tl.where(valid & (ks > 1.e-10), energy, 0.)
    factor = 2.*(1.+ks*(0.25/(alpha*alpha)))/tl.maximum(ks, 1.e-30)
    ef = energy*factor
    x = tl.load(KV+ids*3, valid, 0)
    y = tl.load(KV+ids*3+1, valid, 0)
    z = tl.load(KV+ids*3+2, valid, 0)
    row = tl.program_id(0)*7
    tl.store(Out+row, tl.sum(energy, 0))
    tl.store(Out+row+1, tl.sum((x*x)*ef, 0))
    tl.store(Out+row+2, tl.sum((y*y)*ef, 0))
    tl.store(Out+row+3, tl.sum((z*z)*ef, 0))
    tl.store(Out+row+4, tl.sum((x*y)*ef, 0))
    tl.store(Out+row+5, tl.sum((x*z)*ef, 0))
    tl.store(Out+row+6, tl.sum((y*z)*ef, 0))


def spectral_virial(mesh_fft_raw, convolved_mesh, k_vectors, k_squared,
                    alpha, mesh_dimensions, is_batch, device, dtype):
    nx, ny, nz = mesh_dimensions
    nzh = nz//2+1
    assert mesh_fft_raw.numel() == nx*ny*nzh
    assert mesh_fft_raw.dtype == convolved_mesh.dtype == torch.complex128
    assert k_vectors.dtype == k_squared.dtype == alpha.dtype == dtype == torch.float64
    assert k_vectors.is_contiguous() and k_squared.is_contiguous()
    assert k_vectors.numel() == nx*ny*nzh*3 and alpha.numel() == 1
    ar, ai = mesh_fft_raw.real, mesh_fft_raw.imag
    br, bi = convolved_mesh.real, convolved_mesh.imag
    block = 256
    partial = torch.empty((triton.cdiv(nx*ny*nzh, block), 7), device=device, dtype=dtype)
    _partial[(len(partial),)](ar, ai, br, bi, k_vectors, k_squared, alpha, partial,
        nx, ny, nzh, nz, *ar.stride()[-3:], *br.stride()[-3:], block,
        num_warps=4, enable_fp_fusion=False)
    sums = partial.sum(0)
    trace, xx, yy, zz, xy, xz, yz = sums.unbind()
    return torch.stack((trace-xx, -xy, -xz, -xy, trace-yy, -yz,
                        -xz, -yz, trace-zz)).reshape(1, 3, 3)
