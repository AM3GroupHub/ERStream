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
# The reciprocal sum is distributed over the GPUs of one node with a slab
# decomposition of the mesh.

"""Smooth PME reciprocal sum distributed over the W GPUs of one node (slab decomposition), FP64.

Same physics, conventions and mesh as lean_pme (nvalchemiops 0.4/0.5 conventions: G = 2 pi exp(-k^2/4a^2)/(V k^2),
B-spline deconvolution [sinc]^(2p) clamped at 1e-10, E_i = q_i phi_i - a q_i^2/sqrt(pi) - q_i pi Q/(2 a^2 V)).
Only the order of floating-point summation differs from the single-GPU solve.

Step on rank r (cx = ceil(nx/W) x-planes, cy = ceil(ny/W) y-rows per rank):
  1. spread the charges of the atoms rank r owns into a full (W*cx, ny, nz) real mesh (rows >= nx stay zero);
  2. reduce-scatter along x: rank r holds the summed x-slab [r*cx, (r+1)*cx) of the charge mesh;
  3. 2-D rfft over (y, z) of the slab;
  4. all-to-all: x-slabs -> y-slabs (all x, rows [r*cy, (r+1)*cy) of y);
  5. fft along x, multiply by the influence function, ifft along x;
  6. all-to-all back: y-slabs -> x-slabs; 2-D irfft -> potential on the x-slab;
  7. interpolate potential and field from the own slab only (a full-size mesh that is zero outside the slab), for the
     atoms whose B-spline stencil reaches the slab; partial potentials and forces are summed over ranks by the caller.
The collectives are passed in (`Comm`-like object with reduce_scatter, all_to_all, world, rank), so the same code runs
under NCCL and in a single-process simulation (`SimComm`) used by the tests.
"""
from __future__ import annotations

import math

import torch

TWOPI = 2.0 * math.pi
_PROFILE = __import__('os').environ.get('ERS_PME_PROFILE') == '1'
LAST_TIMES = {}


def plan(mesh, W):
    nx, ny, nz = (int(m) for m in mesh)
    cx, cy = -(-nx // W), -(-ny // W)
    return nx, ny, nz, nz // 2 + 1, cx, cy


def spread_own(positions, charges, cell, mesh, order, W):
    """Step 1: (W*cx, ny, nz) real mesh with the B-spline spread of the given (own) atoms."""
    from erstream.solvers.lean_pme import _spread_into
    nx, ny, nz, nzh, cx, cy = plan(mesh, W)
    full = torch.zeros(W * cx, ny, nz, dtype=torch.float64, device=positions.device)
    cell_inv_t = torch.linalg.inv(cell.detach().double()).T.contiguous()
    if len(positions):
        _spread_into(full[:nx], positions.detach().double(), charges.detach().double(), cell_inv_t, order)
    return full


def slab_forward(slab, mesh, W, *, chunk_bytes=256 << 20):
    """Step 3: 2-D rfft over (y, z) of an x-slab; returns (cx, W*cy, nzh) complex, rows >= ny zero."""
    nx, ny, nz, nzh, cx, cy = plan(mesh, W)
    out = torch.zeros(slab.shape[0], W * cy, nzh, dtype=torch.complex128, device=slab.device)
    batch = max(1,chunk_bytes//max(1,16*ny*nzh))
    for lo in range(0,len(slab),batch):
        out[lo:lo+batch,:ny] = torch.fft.rfft2(slab[lo:lo+batch],dim=(1,2))
    return out


def to_chunks_y(cxy, W):
    """(cx, W*cy, nzh) -> list of W contiguous (cx, cy, nzh) blocks (block w goes to rank w)."""
    return [c.contiguous() for c in torch.chunk(cxy, W, dim=1)]


def spectral(blocks_from_x, rank, cell, alpha, mesh, order, W, compute_virial=False):
    """Step 5 on rank `rank`: blocks_from_x[w] = (cx, cy, nzh) from x-slab w. Returns blocks to send back (same shapes)
    and the partial spectral energy (or reciprocal virial) of this y-slab."""
    nx, ny, nz, nzh, cx, cy = plan(mesh, W)
    dev = blocks_from_x[0].device
    S = torch.cat(blocks_from_x, dim=0)[:nx]                     # (nx, cy, nzh)
    j0 = rank * cy
    j1 = min(ny, j0 + cy)
    cell64 = cell.detach().double()
    recip = TWOPI * torch.linalg.inv(cell64)
    volume = torch.abs(torch.linalg.det(cell64))
    a = float(alpha); inv4a2 = 1.0 / (4.0 * a * a)
    energy = torch.zeros((), dtype=torch.float64, device=dev)
    virial = torch.zeros(3, 3, dtype=torch.float64, device=dev) if compute_virial else None
    if j1 > j0:
        Sv = torch.fft.fft(S[:, : j1 - j0], dim=0)
        mx = torch.fft.fftfreq(nx, d=1.0 / nx, device=dev, dtype=torch.float64)
        my = torch.fft.fftfreq(ny, d=1.0 / ny, device=dev, dtype=torch.float64)[j0:j1]
        mz = torch.fft.rfftfreq(nz, d=1.0 / nz, device=dev, dtype=torch.float64)
        bx = torch.special.sinc(mx / nx) ** order
        by = torch.special.sinc(my / ny) ** order
        bz = torch.special.sinc(mz / nz) ** order
        kx = recip[0, 0] * mx[:, None, None] + recip[0, 1] * my[None, :, None] + recip[0, 2] * mz[None, None, :]
        ky = recip[1, 0] * mx[:, None, None] + recip[1, 1] * my[None, :, None] + recip[1, 2] * mz[None, None, :]
        kz = recip[2, 0] * mx[:, None, None] + recip[2, 1] * my[None, :, None] + recip[2, 2] * mz[None, None, :]
        k2 = kx * kx + ky * ky + kz * kz
        if not compute_virial:
            del kx, ky, kz
        sf = (bx[:, None, None] * by[None, :, None] * bz[None, None, :]).clamp_min(1e-10)
        ok = k2 >= 1e-10
        k2s = torch.where(ok, k2, torch.ones_like(k2))
        fac = torch.where(ok, TWOPI * torch.exp(-k2s * inv4a2) / (k2s * volume * sf * sf), torch.zeros_like(k2))
        if j0 == 0:
            fac[0, 0, 0] = 0.0
        wz = torch.full((nzh,), 2.0, device=dev, dtype=torch.float64); wz[0] = 1.0
        if nz % 2 == 0:
            wz[-1] = 1.0
        density = (Sv.real.square() + Sv.imag.square()) * fac * wz[None, None, :]
        energy = density.sum()
        if compute_virial:
            ek = density * torch.where(ok, 2 * (1 + k2s * inv4a2) / k2s, 0.)
            ks = (kx, ky, kz)
            for i in range(3):
                for j in range(3):
                    virial[i, j] = (energy if i == j else 0.) - (ks[i] * ks[j] * ek).sum()
        del density
        if compute_virial:
            del kx, ky, kz, ek, ks
        Sv *= fac
        S = torch.zeros(nx, cy, nzh, dtype=torch.complex128, device=dev)
        S[:, : j1 - j0] = torch.fft.ifft(Sv, dim=0, norm="forward")
    full = torch.zeros(W * cx, cy, nzh, dtype=torch.complex128, device=dev)
    full[:nx] = S
    return [c.contiguous() for c in torch.chunk(full, W, dim=0)], (virial if compute_virial else energy)


def spectral_bounded(blocks_from_x, rank, cell, alpha, mesh, order, W, *, chunk_points=262144,
                     return_energy=True):
    """Bound both FFT batches and influence temporaries, preserving FP64 ops.

    Each x-line is independent. Transform bounded y/z column batches; the
    existing full-slab FFT can request a huge cuFFT workspace at W=2.
    """
    nx, ny, nz, nzh, cx, cy = plan(mesh, W)
    S = torch.cat(blocks_from_x, dim=0)[:nx]
    dev = S.device
    j0, j1 = rank*cy, min(ny,(rank+1)*cy)
    energy = torch.zeros((),dtype=torch.float64,device=dev)
    if j1 > j0:
        recip = TWOPI*torch.linalg.inv(cell.detach().double())
        volume = torch.abs(torch.linalg.det(cell.detach().double()))
        inv4a2 = 1./(4.*float(alpha)*float(alpha))
        mx = torch.fft.fftfreq(nx,d=1./nx,device=dev,dtype=torch.float64)
        my = torch.fft.fftfreq(ny,d=1./ny,device=dev,dtype=torch.float64)[j0:j1]
        mz = torch.fft.rfftfreq(nz,d=1./nz,device=dev,dtype=torch.float64)
        bx,by,bz = (torch.special.sinc(v/n)**order for v,n in ((mx,nx),(my,ny),(mz,nz)))
        # Match the original FFT-result layout for the optional density.sum.
        density = torch.empty_strided((nx,j1-j0,nzh),(1,nx*nzh,nx),dtype=torch.float64,device=dev) if return_energy else None
        wz = torch.full((nzh,),2.,dtype=torch.float64,device=dev); wz[0] = 1.
        if nz % 2 == 0:
            wz[-1] = 1.
        flat = S.reshape(nx,-1)
        step = max(1,chunk_points//nx)
        for lo in range(0,(j1-j0)*nzh,step):
            hi = min(lo+step,(j1-j0)*nzh)
            ids = torch.arange(lo,hi,device=dev)
            iy, iz = torch.div(ids,nzh,rounding_mode='floor'), ids % nzh
            x,y,z = mx[:,None],my[iy][None,:],mz[iz][None,:]
            Sv = torch.fft.fft(flat[:,lo:hi],dim=0)
            kx = recip[0,0]*x+recip[0,1]*y+recip[0,2]*z
            ky = recip[1,0]*x+recip[1,1]*y+recip[1,2]*z
            kz = recip[2,0]*x+recip[2,1]*y+recip[2,2]*z
            k2 = kx*kx+ky*ky+kz*kz
            del kx,ky,kz
            sf = ((bx[:,None]*by[iy][None,:])*bz[iz][None,:]).clamp_min(1e-10)
            ok = k2 >= 1e-10
            k2s = torch.where(ok,k2,torch.ones_like(k2))
            fac = torch.where(ok,TWOPI*torch.exp(-k2s*inv4a2)/(k2s*volume*sf*sf),torch.zeros_like(k2))
            if j0 == 0 and lo == 0:
                fac[0,0] = 0.
            if return_energy:
                density.reshape(nx,-1)[:,lo:hi] = (Sv.real.square()+Sv.imag.square())*fac*wz[iz][None,:]
            Sv *= fac
            flat[:,lo:hi] = torch.fft.ifft(Sv,dim=0,norm='forward')
        if return_energy:
            energy = density.sum()
        S[:,j1-j0:] = 0
    full = torch.zeros(W*cx,cy,nzh,dtype=torch.complex128,device=dev)
    full[:nx] = S
    return [c.contiguous() for c in torch.chunk(full,W,dim=0)], energy


def memory_estimate(mesh, W, compute_virial=False):
    """Phase upper estimate, including padding, FFT workspace and gather mesh.

    This is analytical admission evidence, not an observed allocator bound.
    """
    nx,ny,nz,nzh,cx,cy = plan(mesh,W)
    real_full = 8*W*cx*ny*nz
    complex_slab = 16*W*cx*cy*nzh
    spectral = (18 if compute_virial else 4)*complex_slab
    return dict(spread=real_full+8*cx*ny*nz,
                spectral=spectral+64*262144,
                gather=real_full+8*cx*ny*nz,
                peak_bytes=max(real_full+8*cx*ny*nz, spectral+64*262144))


def slab_inverse(blocks_from_y, mesh, W):
    """Step 6: blocks_from_y[w] = (cx, cy, nzh) from y-slab w -> real potential on this x-slab, (cx, ny, nz)."""
    nx, ny, nz, nzh, cx, cy = plan(mesh, W)
    C = torch.cat(blocks_from_y, dim=1)[:, :ny]                   # (cx, ny, nzh)
    # Preserve the existing inverse FFT batching: changing it changes CPU low
    # bits for some meshes. Its input buffers are retired immediately afterwards.
    return torch.fft.irfft2(C,s=(ny,nz),dim=(1,2),norm='forward')


def gather_partial(phi_slab, rank, positions, charges, cell, mesh, order, W, work=None):
    """Step 7: partial potential (N,) and gather force (N, 3) from this x-slab only (zero rows elsewhere)."""
    from nvalchemiops.torch.spline import spline_gather_with_force
    nx, ny, nz, nzh, cx, cy = plan(mesh, W)
    dev = positions.device
    n = len(positions)
    x0, x1 = rank * cx, min(nx, (rank + 1) * cx)
    phi = torch.zeros(n, dtype=torch.float64, device=dev)
    gf = torch.zeros(n, 3, dtype=torch.float64, device=dev)
    if x1 <= x0 or n == 0:
        return phi, gf
    cell64 = cell.detach().double()
    cit = torch.linalg.inv(cell64).T.contiguous()
    # atoms whose B-spline stencil can reach planes [x0, x1): a conservative periodic window of order + 1 planes on
    # each side (extra atoms only add zeros, since the mesh is zero outside the slab)
    u = (positions.detach().double() @ torch.linalg.inv(cell64))[:, 0] * nx
    off = torch.remainder(torch.floor(u).to(torch.int64) - (x0 - order - 1), nx)
    sel = torch.nonzero(off < (x1 - x0) + 2 * (order + 1)).flatten()
    if len(sel) == 0:
        return phi, gf
    mesh_full = torch.zeros(nx, ny, nz, dtype=torch.float64, device=dev) if work is None else work
    if work is not None:
        mesh_full.zero_()
    mesh_full[x0:x1] = phi_slab[: x1 - x0]
    p, g = spline_gather_with_force(positions[sel].detach().double(), charges[sel].detach().double(), mesh_full, cell64,
                                    spline_order=order, batch_idx=None, cell_inv_t=cit)
    phi[sel] = p.double(); gf[sel] = g.double()
    return phi, gf


def finish(phi, gforce, charges, cell, alpha):
    """Per-atom energy, dE/dR and dE/dq from the summed potential and gather force (lean_pme formulas)."""
    q = charges.detach().double()
    volume = torch.abs(torch.linalg.det(cell.detach().double()))
    a = float(alpha); Q = q.sum(); sqpi = math.sqrt(math.pi)
    bgc = math.pi * Q / (2.0 * a * a * volume)
    energy = q * phi - q * q * a / sqpi - q * bgc
    dEdq = 2.0 * phi - 2.0 * a * q / sqpi - 2.0 * bgc
    return energy, -2.0 * gforce, dEdq


class SimComm:
    """Single-process stand-in for the W-rank collectives (tests)."""

    def __init__(self, W):
        self.world = W

    def reduce_scatter_all(self, fulls):
        tot = torch.stack(fulls).sum(0)
        return [c.contiguous() for c in torch.chunk(tot, self.world, dim=0)]

    def all_to_all_all(self, sends):
        """sends[r][w] goes from rank r to rank w; returns recv[w][r]."""
        return [[sends[r][w] for r in range(self.world)] for w in range(self.world)]


def simulate(positions, charges, cell, alpha, mesh, order, owners_per_rank, compute_virial=False):
    """Run the distributed algorithm for all ranks in one process; returns (energy, dEdR, dEdq, spectral energy or virial)."""
    W = len(owners_per_rank)
    comm = SimComm(W)
    fulls = [spread_own(positions[o], charges[o], cell, mesh, order, W) for o in owners_per_rank]
    slabs = comm.reduce_scatter_all(fulls)
    sends = [to_chunks_y(slab_forward(s, mesh, W), W) for s in slabs]
    recv = comm.all_to_all_all(sends)
    back, espec = [], 0.0
    for r in range(W):
        b, e = spectral(recv[r], r, cell, alpha, mesh, order, W, compute_virial)
        back.append(b); espec = espec + e
    recv2 = comm.all_to_all_all(back)
    phi = torch.zeros(len(positions), dtype=torch.float64, device=positions.device)
    gf = torch.zeros(len(positions), 3, dtype=torch.float64, device=positions.device)
    for r in range(W):
        ps = slab_inverse(recv2[r], mesh, W)
        p, g = gather_partial(ps, r, positions, charges, cell, mesh, order, W)
        phi += p; gf += g
    energy, dEdR, dEdq = finish(phi, gf, charges, cell, alpha)
    if compute_virial:
        volume = torch.abs(torch.linalg.det(cell.double()))
        espec -= torch.eye(3, dtype=cell.dtype, device=cell.device) * (math.pi * charges.sum().square() / (2 * alpha**2 * volume))
    return energy, dEdR, dEdq, espec


def run_rank(comm, positions, charges, own, cell, alpha, mesh, order, compute_virial=False):
    """The collective PME step on this rank (all ranks call it together). positions/charges: all atoms (identical on
    every rank); own: indices of the atoms this rank spreads. Returns the (N, 4) buffer [phi, gather force] and the
    spectral energy (or virial with compute_virial), both summed onto rank 0 (other ranks hold their partial values)."""
    import time
    import torch.distributed as dist
    W, rank = comm.world, comm.rank
    nx, ny, nz, nzh, cx, cy = plan(mesh, W)
    times = {}
    prof = _PROFILE
    def tick(name, t=[time.perf_counter()]):
        if prof:
            torch.cuda.synchronize(positions.device); now = time.perf_counter(); times[name] = round(now - t[0], 4); t[0] = now
    tick('start')
    full = spread_own(positions[own], charges[own], cell, mesh, order, W)
    tick('spread')
    slab = torch.empty(cx, ny, nz, dtype=torch.float64, device=full.device)
    dist.reduce_scatter_tensor(slab, full, op=dist.ReduceOp.SUM)
    del full  # No full real mesh remains resident through the spectral phase.
    tick('reduce_scatter')
    sends = to_chunks_y(slab_forward(slab, mesh, W), W)
    del slab
    tick('fft_yz')
    recv = [torch.empty_like(sends[0]) for _ in range(W)]
    dist.all_to_all(recv, sends)
    del sends
    tick('all_to_all_1')
    if compute_virial:
        back, energy = spectral(recv, rank, cell, alpha, mesh, order, W, True)
    else:
        back, energy = spectral_bounded(recv, rank, cell, alpha, mesh, order, W, return_energy=False)
    del recv
    tick('fft_x_influence')
    recv2 = [torch.empty_like(back[0]) for _ in range(W)]
    dist.all_to_all(recv2, back)
    del back
    tick('all_to_all_2')
    phi_slab = slab_inverse(recv2, mesh, W)
    del recv2
    tick('ifft_yz')
    phi, gf = gather_partial(phi_slab, rank, positions, charges, cell, mesh, order, W)
    del phi_slab
    tick('gather')
    buf = torch.cat([phi[:, None], gf], dim=1).contiguous()
    e = energy.clone() if compute_virial else energy.reshape(1).clone()
    if compute_virial and rank == 0:
        volume = torch.abs(torch.linalg.det(cell.double()))
        eb = math.pi * charges.double().sum().square() / (2 * float(alpha)**2 * volume)
        e -= torch.eye(3, dtype=e.dtype, device=e.device) * eb
    dist.reduce(buf, dst=0, op=dist.ReduceOp.SUM)
    dist.reduce(e, dst=0, op=dist.ReduceOp.SUM)
    tick('reduce')
    LAST_TIMES.clear(); LAST_TIMES.update(times)
    return buf, e
