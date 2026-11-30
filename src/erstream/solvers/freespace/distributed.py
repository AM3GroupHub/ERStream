# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Rank-local Hockney convolution, with x/y slab transposes and owned receivers.

The sampled kernel, assignment, cloud-self correction and near/far kernels are
those of FreeSpaceFFT. Only reduction and FFT order change. No periodic images.
"""
import math

import torch

from erstream.solvers.dist_pme import plan, slab_forward, to_chunks_y
from erstream.solvers.freespace.fft_solver import FreeSpaceFFT
from erstream.solvers.freespace.solver import COULOMB


class Collectives:
    def __init__(self, comm):
        self.rank, self.world = comm.rank, comm.world
        self.comm = comm

    def exchange(self, sends):
        import torch.distributed as dist
        # NCCL complex collectives are expressed as pairs of real numbers.
        real = [torch.view_as_real(x).contiguous() for x in sends]
        recv = [torch.empty_like(real[0]) for _ in real]
        self.comm.wait(dist.all_to_all(recv, real, async_op=True), getattr(self.comm, 'check', None))
        return [torch.view_as_complex(x) for x in recv]

    def scatter(self, full):
        import torch.distributed as dist
        out = torch.empty_like(full[:full.shape[0] // self.world])
        self.comm.wait(dist.reduce_scatter_tensor(out, full, async_op=True), getattr(self.comm, 'check', None))
        return out

    def sum(self, value):
        import torch.distributed as dist
        self.comm.wait(dist.all_reduce(value, async_op=True), getattr(self.comm, 'check', None))
        return value


class DistributedFreeSpaceFFT(FreeSpaceFFT):
    """All ranks call solve with identical FP64 positions and projected charges.

    Spectrum and FFT workspace are slabs. Spread uses one full padded real mesh
    per rank; this deliberate staging cost is included in the memory estimate.
    """
    def __init__(self, ops, **kwargs):
        super().__init__(**kwargs)
        self.ops = ops
        self.devices = None  # each process uses only its own device

    def forward_slab(self, slab, padded):
        recv = self.ops.exchange(to_chunks_y(slab_forward(slab, padded, self.ops.world), self.ops.world))
        return torch.fft.fft(torch.cat(recv, 0)[:padded[0]], dim=0)

    def inverse_slab(self, spectrum, padded):
        nx, ny, nz, _, cx, cy = plan(padded, self.ops.world)
        full = spectrum.new_zeros(self.ops.world * cx, cy, nz // 2 + 1)
        full[:nx] = torch.fft.ifft(spectrum, dim=0)
        recv = self.ops.exchange([x.contiguous() for x in full.chunk(self.ops.world, 0)])
        return torch.fft.irfft2(torch.cat(recv, 1)[:, :ny], s=(ny, nz), dim=(1, 2))

    def kernel_spectrum(self, shape, padded, dev):
        nx, ny, nz, _, cx, _ = plan(padded, self.ops.world)
        axes = []
        for axis, (m, p) in enumerate(zip(shape, padded)):
            a = (torch.arange(cx, device=dev) + self.ops.rank * cx if axis == 0
                 else torch.arange(p, device=dev))
            axes.append(torch.where(a < m, a, a - p).double() * self.spacing)
        r2 = axes[0][:, None, None].square() + axes[1][None, :, None].square() + axes[2][None, None, :].square()
        radius = r2.clamp_min(1e-30).sqrt()
        g = torch.erf(self.beta * radius) / radius
        g = torch.where(r2 == 0, 2 * self.beta / math.sqrt(math.pi), g)
        g[torch.arange(cx, device=dev) + self.ops.rank * cx >= nx] = 0
        return self.forward_slab(g, padded)

    def owned(self, n, dev):
        return torch.arange(n * self.ops.rank // self.ops.world,
                            n * (self.ops.rank + 1) // self.ops.world, device=dev)

    def mesh(self, r, q):
        b, W, rank = self.box, self.ops.world, self.ops.rank
        P = b['padded']
        nx, ny, nz, _, cx, _ = plan(P, W)
        full = q.new_zeros(W * cx, ny, nz)
        own = self.owned(len(q), q.device)
        flat = full.flatten()
        for ids_own in own.split(self.chunk):
            ids, w, _ = self._nodes(r[ids_own], derivatives=False)
            flat.index_add_(0, ids.flatten(), (q[ids_own, None] * w).flatten())
        if len(own):
            del ids, w, _
        slab = self.ops.scatter(full)
        del full, flat
        spectrum = self.forward_slab(slab, P)
        del slab
        spectrum.mul_(b['spectrum'])
        pot = self.inverse_slab(spectrum, P).flatten()
        del spectrum
        phi, force = torch.zeros_like(q), torch.zeros_like(r)
        start, end = rank * cx * ny * nz, min(nx, (rank + 1) * cx) * ny * nz
        # Only stencils reaching this slab, plus owned atoms for cloud-self.
        cell_x = torch.floor((r[:, 0] - b['origin'][0]) / self.spacing).long()
        atom_ids = torch.arange(len(q), device=q.device)
        owned_all = (atom_ids >= len(q) * rank // W) & (atom_ids < len(q) * (rank + 1) // W)
        reaches = (cell_x + 3 >= rank * cx) & (cell_x - 2 < min(nx, (rank + 1) * cx))
        selected = atom_ids[reaches | owned_all]
        for sel in selected.split(self.chunk):
            ids, w, dw = self._nodes(r[sel])
            mask = (ids >= start) & (ids < end)
            sampled = pot[(ids - start).clamp(0, len(pot) - 1)] * mask
            qq = q[sel]
            phi[sel] = COULOMB * (w * sampled).sum(1)
            force[sel] = -COULOMB * qq[:, None] * (dw * sampled[:, :, None]).sum(1)
            # Cloud self is subtracted once, by atom ownership, not per slab.
            owned = owned_all[sel]
            own_ids = sel[owned]
            kw = w[owned] @ b['local']
            phi[own_ids] -= COULOMB * q[own_ids] * (w[owned] * kw).sum(1)
            force[own_ids] += COULOMB * q[own_ids, None].square() * (dw[owned] * kw[:, :, None]).sum(1)
        return self.ops.sum(phi), self.ops.sum(force)

    def near(self, r, q):
        own = self.owned(len(q), q.device)
        phi, force = torch.zeros_like(q), torch.zeros_like(r)
        if not len(own):
            stats = dict(directed_pairs=0)
        elif r.is_cuda:
            from erstream.solvers.freespace.near_triton import near_cuda
            _, p, f, stats = near_cuda(r, q, self.cutoff, self.beta, alpha=self.alpha, receivers=own, block=self.block,
                                      max_atoms=max(40000, len(q)), max_bins=50_000_000,
                                      max_occupancy=1 << 16, max_adjacent_visits=1 << 20,
                                      max_total_visits=1 << 40)
            phi[own], force[own] = p, f
        else:
            # CPU oracle uses the same receiver partition and pair formula.
            from erstream.solvers.freespace.split import near_kernel
            pairs = 0
            for t in own.split(128):
                d = r[t, None] - r[None, :]
                r2 = d.square().sum(-1)
                keep = (r2 < self.cutoff ** 2) & (t[:, None] != torch.arange(len(q), device=q.device))
                v, sl = near_kernel(r2, self.beta, self.cutoff, self.alpha)
                v, sl = v * keep, sl * keep
                phi[t] = COULOMB * (v * q).sum(1)
                force[t] = -COULOMB * q[t, None] * ((sl * q)[:, :, None] * d).sum(1)
                pairs += int(keep.sum())
            stats = dict(directed_pairs=pairs)
        return self.ops.sum(phi), self.ops.sum(force), stats

    def far(self, r, q, targets, sources):
        own = self.owned(len(targets), targets.device)
        p, f = super().far(r, q, targets[own], sources)
        phi, force = q.new_zeros(len(targets)), r.new_zeros(len(targets), 3)
        phi[own], force[own] = p, f
        return self.ops.sum(phi), self.ops.sum(force)


def install(solver, comm):
    """Keep the IsolatedSolver policy; replace only its split implementation."""
    old = solver.split
    keys = ('alpha', 'beta', 'spacing', 'cutoff', 'margin', 'core_quantile', 'max_outside_fraction',
            'chunk', 'near_backend', 'block', 'max_grid_points', 'box_state')
    solver.split = DistributedFreeSpaceFFT(Collectives(comm), **{k: getattr(old, k) for k in keys})
    solver.devices = None
