# SPDX-FileCopyrightText: Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified by Xiaoyun Yu and ERStream contributors, 2026: this file is a changed
# version of the NVIDIA ALCHEMI Toolkit-Ops PME reciprocal-space implementation.
# The mesh storage and scheduling were rewritten as a memory-lean, in-place
# single-buffer solver with chunked spreading and gathering.

"""Memory-lean PME reciprocal-space energy: drop-in for nvalchemiops
``pme_reciprocal_space(..., energy_reduction="atom")``.

Same physics, same conventions as nvalchemiops 0.4 (G = 2*pi exp(-k^2/4a^2)/(V k^2),
deconvolution by [sinc(mx/Nx) sinc(my/Ny) sinc(mz/Nz)]^(2p) clamped at 1e-10,
per-atom E_i = q_i phi_i - a q_i^2/sqrt(pi) - q_i pi Q/(2 a^2 V)).

Memory: ONE mesh buffer of nx*ny*2*(nz//2+1) reals (~8 B/point in FP64), used
in place as the real charge/potential grid AND the complex half spectrum
(FFTW-style padded in-place layout), plus bounded chunk temporaries
(``chunk_bytes``). The 3-D FFT is done as batched 2-D (y,z) rffts over
x-slabs + 1-D ffts along x over y-chunks; k, k^2, the influence function,
energy density and virial are generated per y-chunk on the fly. No
(...,3) k-vector grid, no einsum/gemm, no int32-sized BLAS calls.

Autograd: first-order derivatives w.r.t. positions, charges and cell are
computed in the forward pass (same direct formulas as nvalchemiops'
cached first-grad path) and returned for any per-system-uniform cotangent
(the engine differentiates ``atom_energy.sum()``). Non-uniform cotangents or
create_graph=True fall back to the stock nvalchemiops graph (correct but
not memory-lean); set LEAN_PME_STRICT=1 to raise instead.
"""
from __future__ import annotations

import math
import os

import torch
import warp as wp

__all__ = ["lean_pme_reciprocal_space", "next_smooth", "smooth_mesh", "install", "mesh_bytes", "chunk_budget"]

TWOPI = 2.0 * math.pi

import contextlib
import contextvars

#: Per-call temporary budget set by the caller (evaluator option ``pme_chunk_bytes``); None = env/default.
_CHUNK_BYTES = contextvars.ContextVar('lean_pme_chunk_bytes', default=None)


@contextlib.contextmanager
def chunk_budget(nbytes):
    """Bound the per-chunk temporaries of the lean PME evaluation to about ``nbytes`` (None: unchanged).

    The persistent mesh buffer is unaffected. Results agree with any other budget up to the floating-point
    reordering of the chunked energy/virial sums (FFT and per-point arithmetic are identical)."""
    if nbytes is not None and (int(nbytes) != nbytes or nbytes < 1 << 20):
        raise ValueError('pme_chunk_bytes must be an integer >= 1 MiB')
    token = _CHUNK_BYTES.set(None if nbytes is None else int(nbytes))
    try:
        yield
    finally:
        _CHUNK_BYTES.reset(token)


# ---------------------------------------------------------------- mesh rules
def next_smooth(n: int, primes=(2, 3, 5, 7)) -> int:
    """Smallest m >= n whose prime factors are all in ``primes`` (never coarser)."""
    m = max(int(n), 1)
    while True:
        r = m
        for p in primes:
            while r % p == 0:
                r //= p
        if r == 1:
            return m
        m += 1


def smooth_mesh(mesh, primes=(2, 3, 5, 7)):
    return tuple(next_smooth(int(n), primes) for n in mesh)


def mesh_bytes(mesh, real_bytes=8):
    """Persistent mesh buffer bytes (excluding chunk temporaries)."""
    nx, ny, nz = mesh
    return nx * ny * 2 * (nz // 2 + 1) * real_bytes


def peak_bytes(mesh, *, compute_virial=False, chunk_bytes=None, real_bytes=8):
    """Planner bound of one lean PME evaluation: the persistent buffer plus chunk temporaries.

    Uses the chunk shapes ``_lean_single`` actually takes (at least one x-slab / y-row, whatever the budget): the
    2-D rfft output of one x-chunk plus an equal cuFFT workspace, or the spectral temporaries of one y-chunk
    (about 176 B per complex point, 240 B with the virial; RTX 5090 FP64 receipts), whichever is larger, and never
    above the whole-mesh rate of about 48 B (80 B) per point measured for meshes that fit in one chunk."""
    if chunk_bytes is None:
        chunk_bytes = int(float(os.environ.get("LEAN_PME_CHUNK_GIB", "2")) * (1 << 30))
    nx, ny, nz = (int(m) for m in mesh)
    nzh = nz // 2 + 1
    cx = min(nx, _chunk(ny * nzh, 2 * real_bytes, chunk_bytes))
    cy = min(ny, _chunk(nx * nzh, 2 * 8 * 6, chunk_bytes))
    x_term = 2. * 2 * real_bytes * cx * ny * nzh
    y_term = (240. if compute_virial else 176.) * cy * nx * nzh
    whole = (80. if compute_virial else 48.) * nx * ny * nz
    return float(mesh_bytes(mesh, real_bytes)) + min(whole, max(x_term, y_term))


# ---------------------------------------------------------------- warp spread
def _spread_into(mesh_view, positions, charges, cell_inv_t, order):
    """Zero ``mesh_view`` (contiguous (nx,ny,nz)) and B-spline spread charges into it
    with nvalchemiops' own per-order Warp kernel (no new mesh allocation)."""
    from nvalchemiops.torch.spline import _PER_ORDER_SPREAD_KERNELS
    from nvalchemiops.torch.types import get_wp_dtype, get_wp_mat_dtype, get_wp_vec_dtype
    from nvalchemiops.math.spline import spline_spread as _spread_launch
    from nvalchemiops.torch._warp_op_helpers import scoped_torch_warp_stream

    dt = positions.dtype
    wdt, wvec, wmat = get_wp_dtype(dt), get_wp_vec_dtype(dt), get_wp_mat_dtype(dt)
    mesh_view.zero_()
    pos = positions.detach().contiguous()
    val = charges.detach().to(dt).contiguous()
    cit = cell_inv_t.detach().to(dt).contiguous()

    @scoped_torch_warp_stream
    def _launch(pos, val, cit, mesh_view):
        device = wp.device_from_torch(pos.device)
        wpos = wp.from_torch(pos, dtype=wvec, requires_grad=False)
        wval = wp.from_torch(val, dtype=wdt, requires_grad=False)
        wcit = wp.from_torch(cit, dtype=wmat, requires_grad=False)
        wmesh = wp.from_torch(mesh_view, dtype=wdt, requires_grad=False)
        k = _PER_ORDER_SPREAD_KERNELS[wdt].get(order)
        if k is not None:
            wp.launch(k, dim=pos.shape[0], inputs=[wpos, wval, wcit], outputs=[wmesh], device=device)
        else:
            _spread_launch(wpos, wval, wcit, order, wmesh, wp_dtype=wdt, device=device)
        return mesh_view

    _launch(pos, val, cit, mesh_view)


# ---------------------------------------------------------------- core (no autograd)
def _chunk(n_other, elem_bytes, chunk_bytes):
    return max(1, int(chunk_bytes // max(1, n_other * elem_bytes)))


@torch.no_grad()
def _lean_single(positions, charges, cell, alpha, mesh, order, *, need_force, need_virial,
                 mesh_dtype=torch.float64, chunk_bytes=2 << 30, stats=None):
    """One system. Returns (atom_energy, dEdR|None, dEdq, virial(3,3)|None).
    cell: (3,3). All outputs in positions.dtype (FP64 expected)."""
    from nvalchemiops.torch.spline import spline_gather_with_force, spline_gather

    dev = positions.device
    out_dt = positions.dtype
    nx, ny, nz = (int(m) for m in mesh)
    nzh = nz // 2 + 1
    cell64 = cell.detach().to(torch.float64)
    cell_inv = torch.linalg.inv(cell64)
    cell_inv_t = cell_inv.transpose(0, 1).contiguous()
    recip = TWOPI * cell_inv                      # k_c = sum_d recip[c,d] m_d
    volume = torch.abs(torch.linalg.det(cell64))
    a = float(alpha)
    inv4a2 = 1.0 / (4.0 * a * a)
    rdt = mesh_dtype
    cdt = torch.complex128 if rdt == torch.float64 else torch.complex64
    esz = torch.empty((), dtype=rdt).element_size()

    # single persistent buffer: padded real layout == complex half spectrum
    buf = torch.empty(nx * ny * 2 * nzh, dtype=rdt, device=dev)
    R = buf[: nx * ny * nz].view(nx, ny, nz)
    C = torch.view_as_complex(buf.view(nx, ny, nzh, 2))

    pos_m = positions.detach().to(rdt)
    _spread_into(R, pos_m, charges, cell_inv_t.to(rdt), order)

    # (1) forward 2-D rfft over (y,z), x-slabs from the LAST slab backwards
    cx = _chunk(ny * nzh, 2 * esz, chunk_bytes)
    starts = list(range(0, nx, cx))
    for i0 in reversed(starts):
        i1 = min(nx, i0 + cx)
        tmp = torch.fft.rfft2(R[i0:i1], dim=(1, 2))
        C[i0:i1].copy_(tmp)
        del tmp

    # (2-4) per y-chunk: fft along x, influence fn + energy/virial, ifft along x
    mx = (torch.fft.fftfreq(nx, d=1.0 / nx, device=dev, dtype=torch.float64))
    my_all = (torch.fft.fftfreq(ny, d=1.0 / ny, device=dev, dtype=torch.float64))
    mz = (torch.fft.rfftfreq(nz, d=1.0 / nz, device=dev, dtype=torch.float64))
    bx = torch.special.sinc(mx / nx) ** order
    by_all = torch.special.sinc(my_all / ny) ** order
    bz = torch.special.sinc(mz / nz) ** order
    wz = torch.full((nzh,), 2.0, device=dev, dtype=torch.float64)
    wz[0] = 1.0
    if nz % 2 == 0:
        wz[-1] = 1.0
    acc = torch.zeros(7, device=dev, dtype=torch.float64)  # E, xx,yy,zz,xy,xz,yz
    cy = _chunk(nx * nzh, 2 * 8 * 6, chunk_bytes)  # ~6 fp64-complex-sized temps
    for j0 in range(0, ny, cy):
        j1 = min(ny, j0 + cy)
        S = torch.fft.fft(C[:, j0:j1, :], dim=0)       # full 3-D spectrum for these my
        my = my_all[j0:j1]
        kx = (recip[0, 0] * mx[:, None, None] + recip[0, 1] * my[None, :, None] + recip[0, 2] * mz[None, None, :])
        ky = (recip[1, 0] * mx[:, None, None] + recip[1, 1] * my[None, :, None] + recip[1, 2] * mz[None, None, :])
        kz = (recip[2, 0] * mx[:, None, None] + recip[2, 1] * my[None, :, None] + recip[2, 2] * mz[None, None, :])
        k2 = kx * kx + ky * ky + kz * kz
        sf = (bx[:, None, None] * by_all[j0:j1][None, :, None] * bz[None, None, :]).clamp_min(1e-10)
        ok = k2 >= 1e-10
        k2s = torch.where(ok, k2, torch.ones_like(k2))
        fac = torch.where(ok, TWOPI * torch.exp(-k2s * inv4a2) / (k2s * volume * sf * sf), torch.zeros_like(k2))
        del sf
        if j0 == 0:
            fac[0, 0, 0] = 0.0
        if need_virial or stats is not None:
            S64 = S if S.dtype == torch.complex128 else S.to(torch.complex128)
            e = (S64.real.square() + S64.imag.square()) * fac * wz[None, None, :]
            del S64
            acc[0] += e.sum()
            if need_virial:
                ekf = e * (2.0 * (1.0 + k2s * inv4a2) / k2s)
                ekf = torch.where(ok, ekf, torch.zeros_like(ekf))
                acc[1] += (kx * kx * ekf).sum()
                acc[2] += (ky * ky * ekf).sum()
                acc[3] += (kz * kz * ekf).sum()
                acc[4] += (kx * ky * ekf).sum()
                acc[5] += (kx * kz * ekf).sum()
                acc[6] += (ky * kz * ekf).sum()
                del ekf
            del e
        del kx, ky, kz, k2, k2s, ok
        S *= fac.to(rdt)
        del fac
        C[:, j0:j1, :].copy_(torch.fft.ifft(S, dim=0, norm="forward"))
        del S

    # (5) inverse 2-D irfft over (y,z), x-slabs FIRST to LAST
    for i0 in starts:
        i1 = min(nx, i0 + cx)
        tmp = torch.fft.irfft2(C[i0:i1], s=(ny, nz), dim=(1, 2), norm="forward")
        R[i0:i1].copy_(tmp)
        del tmp
    phi_mesh = R  # potential (half-G convention), contiguous (nx,ny,nz)

    pos_g = positions.detach().to(rdt)
    q_g = charges.detach().to(rdt)
    cit_g = cell_inv_t.to(rdt)
    if need_force:
        phi, gforce = spline_gather_with_force(pos_g, q_g, phi_mesh, cell64.to(rdt),
                                               spline_order=order, batch_idx=None, cell_inv_t=cit_g)
        dEdR = gforce.mul_(-2.0).to(out_dt)     # in place: the same product, no second (N, 3) array
        del gforce
    else:
        phi = spline_gather(pos_g, phi_mesh, cell64.to(rdt), spline_order=order, batch_idx=None,
                            cell_inv_t=cit_g)
        dEdR = None
    del R, C, phi_mesh, buf
    if stats is not None:
        stats["mesh_buffer_bytes"] = nx * ny * 2 * nzh * esz
        stats["spectral_energy"] = float(acc[0])

    q = charges.detach().to(torch.float64)
    phi = phi.to(torch.float64)
    Q = q.sum()
    sqpi = math.sqrt(math.pi)
    bgc = math.pi * Q / (2.0 * a * a * volume)
    energy = q * phi - q * q * a / sqpi - q * bgc
    dEdq = 2.0 * phi - 2.0 * a * q / sqpi - 2.0 * bgc
    virial = None
    if need_virial:
        tr = acc[0]
        xx, yy, zz, xy, xz, yz = acc[1:]
        kk = torch.stack([torch.stack([xx, xy, xz]), torch.stack([xy, yy, yz]), torch.stack([xz, yz, zz])])
        eb = math.pi * Q * Q / (2.0 * a * a * volume)   # background energy (subtracted)
        virial = torch.eye(3, device=dev, dtype=torch.float64) * (tr - eb) - kk
    return energy.to(out_dt), dEdR, dEdq.to(out_dt), virial


# ---------------------------------------------------------------- autograd wrapper
def _systems(batch_idx, n, nsys):
    if nsys == 1 or batch_idx is None:
        return [(0, n)]
    counts = torch.bincount(batch_idx.long(), minlength=nsys).cpu().tolist()
    out, s = [], 0
    for c in counts:
        out.append((s, s + c))
        s += c
    return out


class _LeanPME(torch.autograd.Function):
    @staticmethod
    def forward(ctx, positions, charges, cell, alpha, mesh, order, batch_idx, opts):
        need_pos = positions.requires_grad
        need_cell = cell.requires_grad
        nsys = cell.shape[0]
        n = positions.shape[0]
        spans = _systems(batch_idx, n, nsys)
        single = len(spans) == 1 and spans[0] == (0, n)
        # One system: the per-system arrays are the outputs (no zero-filled copies to assemble into).
        energy = None if single else torch.empty(n, dtype=positions.dtype, device=positions.device)
        dEdR = None if single else (torch.zeros_like(positions) if (need_pos or need_cell) else None)
        dEdq = None if single else torch.empty_like(energy)
        dEdcell = torch.zeros_like(cell) if need_cell else None
        for s, (b, e) in enumerate(spans):
            if e == b:
                continue
            en, dr, dq, vir = _lean_single(positions[b:e], charges[b:e], cell[s], alpha, mesh, order,
                                           need_force=(need_pos or need_cell), need_virial=need_cell, **opts)
            if single:
                energy, dEdq = en, dq
                dEdR = dr if (need_pos or need_cell) else None
            else:
                energy[b:e] = en
                dEdq[b:e] = dq
                if dr is not None:
                    dEdR[b:e] = dr
            if need_cell:
                # cell^T dE/dcell = -W - sum_i r_i (x) dE/dR_i
                pos_term = positions[b:e].detach().double().T @ dr.double()
                target = -vir - pos_term
                dEdcell[s] = torch.linalg.solve(cell[s].detach().double().T, target).to(cell.dtype)
        ctx.save_for_backward(positions, charges, cell, batch_idx if batch_idx is not None else torch.empty(0))
        ctx.cached = (dEdR, dEdq, dEdcell)
        ctx.meta = (alpha, mesh, order, nsys, batch_idx is not None)
        return energy

    @staticmethod
    def backward(ctx, g):
        positions, charges, cell, batch_idx = ctx.saved_tensors
        alpha, mesh, order, nsys, has_b = ctx.meta
        if not has_b:
            batch_idx = None
        if ctx.cached is None:
            # Derivatives already consumed by an earlier backward of this graph (retain_graph): recompute.
            return _stock_vjp(positions, charges, cell, alpha, mesh, order, batch_idx, g)
        dEdR, dEdq, dEdcell = ctx.cached
        n = positions.shape[0]
        spans = _systems(batch_idx, n, nsys)
        uniform = not torch.is_grad_enabled()
        scales = []
        if uniform:
            for (b, e) in spans:
                gs = g[b:e]
                if gs.numel() == 0:
                    scales.append(0.0); continue
                if gs.stride() == (0,) or gs.numel() == 1:
                    scales.append(gs.reshape(-1)[0]); continue
                if bool((gs.max() != gs.min()).item()):
                    uniform = False; break
                scales.append(gs.reshape(-1)[0])
        if not uniform:
            if os.environ.get("LEAN_PME_STRICT") == "1":
                raise RuntimeError("lean_pme: non-uniform cotangent / create_graph unsupported (LEAN_PME_STRICT=1)")
            return _stock_vjp(positions, charges, cell, alpha, mesh, order, batch_idx, g)
        gp = gq = gc = None
        if (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]) and len(spans) == 1:
            # One system: scale the cached derivatives in place by the scalar cotangent (the same products,
            # without second (N, 3)/(N,) arrays or a host sync). They are consumed: a repeated backward
            # (retain_graph) takes the stock path below.
            sc = scales[0]
            ctx.cached = None
            if ctx.needs_input_grad[0]:
                gp = dEdR.mul_(sc)
            if ctx.needs_input_grad[1]:
                gq = dEdq.mul_(sc)
        elif ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            atom_scale = torch.empty(n, dtype=positions.dtype, device=positions.device)
            for (b, e), sc in zip(spans, scales):
                atom_scale[b:e] = sc
            if ctx.needs_input_grad[0]:
                gp = dEdR * atom_scale[:, None]
            if ctx.needs_input_grad[1]:
                gq = dEdq * atom_scale
        if ctx.needs_input_grad[2]:
            gc = dEdcell * torch.stack([torch.as_tensor(s, dtype=cell.dtype, device=cell.device) for s in scales]).view(-1, 1, 1)
        return gp, gq, gc, None, None, None, None, None


def _stock_vjp(positions, charges, cell, alpha, mesh, order, batch_idx, g):
    from nvalchemiops.torch.interactions.electrostatics.pme import pme_reciprocal_space as stock
    create = torch.is_grad_enabled()
    with torch.enable_grad():
        p = positions.detach().requires_grad_(positions.requires_grad)
        q = charges.detach().requires_grad_(charges.requires_grad)
        c = cell.detach().requires_grad_(cell.requires_grad)
        if create:
            p, q, c = positions, charges, cell
        en = stock(p, q, c, alpha=alpha, mesh_dimensions=mesh, spline_order=order,
                   batch_idx=batch_idx, energy_reduction="atom")
        ins = [t for t in (p, q, c) if t.requires_grad]
        gr = torch.autograd.grad(en, ins, grad_outputs=g, allow_unused=True, create_graph=create)
    it = iter(gr)
    return (next(it) if p.requires_grad else None, next(it) if q.requires_grad else None,
            next(it) if c.requires_grad else None, None, None, None, None, None)


def lean_pme_reciprocal_space(positions, charges, cell, alpha, mesh_dimensions=None, mesh_spacing=None,
                              spline_order=5, batch_idx=None, k_vectors=None, k_squared=None,
                              energy_reduction="atom", *, smooth=None, mesh_dtype=None,
                              chunk_bytes=None, stats=None, **unused):
    """Drop-in for nvalchemiops ``pme_reciprocal_space`` (energy-only call form).
    ``k_vectors``/``k_squared`` are accepted and ignored (never materialised).
    smooth: round mesh UP to 7-smooth sizes (default env LEAN_PME_SMOOTH, '1' = on).
    mesh_dtype: torch.float64 (default) or torch.float32 (env LEAN_PME_FP32=1)."""
    if unused.get("compute_forces") or unused.get("compute_charge_gradients") or unused.get("compute_virial"):
        raise NotImplementedError("lean_pme supports the energy-autograd call form only")
    if mesh_dimensions is None:
        raise ValueError("lean_pme requires explicit mesh_dimensions")
    if torch.is_tensor(alpha):
        if alpha.numel() != 1:
            raise NotImplementedError("lean_pme: scalar alpha only")
        alpha = float(alpha.reshape(-1)[0])
    if smooth is None:
        smooth = os.environ.get("LEAN_PME_SMOOTH", "0") == "1"
    mesh = tuple(int(m) for m in mesh_dimensions)
    if smooth:
        mesh = smooth_mesh(mesh)
    if mesh_dtype is None:
        mesh_dtype = torch.float32 if os.environ.get("LEAN_PME_FP32") == "1" else torch.float64
    if chunk_bytes is None:
        chunk_bytes = _CHUNK_BYTES.get()
    if chunk_bytes is None:
        chunk_bytes = int(float(os.environ.get("LEAN_PME_CHUNK_GIB", "2")) * (1 << 30))
    cell3 = cell if cell.dim() == 3 else cell.unsqueeze(0)
    opts = dict(mesh_dtype=mesh_dtype, chunk_bytes=chunk_bytes, stats=stats)
    energy = _LeanPME.apply(positions, charges, cell3, alpha, mesh, int(spline_order), batch_idx, opts)
    if energy_reduction == "system":
        nsys = cell3.shape[0]
        idx = torch.zeros_like(energy, dtype=torch.long) if batch_idx is None else batch_idx.long()
        return torch.zeros(nsys, dtype=energy.dtype, device=energy.device).index_add(0, idx, energy)
    return energy


def install(module=None):
    """Monkeypatch ``mace_er.lr.system.pme_reciprocal_space`` (the symbol the
    SystemLongRangeEnergy.forward call site resolves at call time). Returns the stock fn."""
    if module is None:
        import mace_er.lr.system as module
    stock = module.pme_reciprocal_space
    module.pme_reciprocal_space = lean_pme_reciprocal_space
    module._LEAN_PME_STOCK = stock
    return stock
