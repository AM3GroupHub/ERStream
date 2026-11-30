# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""GPU free-space FFT solver for E = (C/2) sum_{i!=j} q_i q_j erf(alpha r_ij)/r_ij (isolated systems).

Split (validated on CPU at R40, feat/free-space-electrostatics): erf(a r)/r = [erf(a r)-erf(b r)]/r + erf(b r)/r.
  * near  : [erf(a r)-erf(b r)]/r times a C2 cutoff switch (receiver-owned Triton kernel, CSR bins, FP64)
  * mesh  : erf(b r)/r on a uniform grid, order-6 cardinal Lagrange assignment, zero-padded (Hockney) FFT
            convolution with the sampled kernel, gather of potential and gradient, cloud-self subtraction (FP64)
  * far   : atoms outside the fixed mesh box (evaporated molecules) interact exactly with every atom
            (erf(a r)/r, FP64 Triton target x source kernel); pairs inside the box use near+mesh.
Outputs phi_i = dE/dq_i and F_i = -dE/dr_i at fixed charges; E = 0.5 sum_i q_i phi_i.
The near correction has a C2 switch on the outer 10% of its cutoff; the mesh box
is fixed until too many atoms leave it. Mesh membership/replanning can still
switch between approximate and exact energies and must be diagnosed separately.
"""
from itertools import product
import math
import time

import torch

from erstream.solvers.freespace.solver import ALPHA, COULOMB, check_alpha, split_settings
from erstream.solvers.freespace.split import gaussian_kernel

ORDER = 6
SUPPORT = tuple(range(-(ORDER // 2 - 1), ORDER // 2 + 1))   # -2..3


def fft_size(n):
    """Smallest m >= n with only prime factors 2, 3, 5, 7 (cuFFT fast sizes)."""
    m = max(1, int(n))
    while True:
        k = m
        for p in (2, 3, 5, 7):
            while k % p == 0:
                k //= p
        if k == 1:
            return m
        m += 1


def lagrange(u, spacing):
    """Order-6 cardinal Lagrange weights/derivatives per axis, identical to SplitSolver._assignment."""
    cell = torch.floor(u).to(torch.int64)
    t = u - cell
    basis, derivatives = [], []
    for k in SUPPORT:
        value = torch.ones_like(t)
        for j in SUPPORT:
            if j != k:
                value = value * (t - j) / (k - j)
        derivative = torch.zeros_like(t)
        for omitted in SUPPORT:
            if omitted == k:
                continue
            term = torch.ones_like(t) / (k - omitted)
            for j in SUPPORT:
                if j not in (k, omitted):
                    term = term * (t - j) / (k - j)
            derivative = derivative + term
        basis.append(value)
        derivatives.append(derivative / spacing)
    return cell, torch.stack(basis, 1), torch.stack(derivatives, 1)       # (n,6,3) each


class FreeSpaceFFT:
    def __init__(self, beta=None, spacing=None, cutoff=None, margin=None, core_quantile=0.95,
                 max_outside_fraction=0.05, chunk=131072, near_backend='triton', block=128,
                 max_grid_points=4_000_000_000, devices=None, box_state=None, alpha=ALPHA):
        self.alpha = check_alpha(alpha)
        beta, spacing, cutoff, margin = split_settings(self.alpha, beta, spacing, cutoff, margin)
        if not 0 < beta < self.alpha:
            raise ValueError('0 < beta < alpha required')
        self.beta, self.spacing, self.cutoff, self.margin = float(beta), float(spacing), float(cutoff), float(margin)
        self.core_quantile, self.max_outside_fraction = core_quantile, max_outside_fraction
        self.chunk, self.near_backend, self.block = int(chunk), near_backend, int(block)
        self.max_grid_points = int(max_grid_points)
        self.devices = list(devices) if devices else None
        self._pool = None
        self.replan_refused = 0
        self.box = None
        self.box_state = box_state
        self.replans = 0
        self.last = {}

    # ---------------------------------------------------------------- planning
    def plan(self, r):
        d = r.detach()
        # Robust centre: coordinate-wise median (evaporated molecules cannot move it), then a
        # quantile-based core radius; for a uniform sphere a fraction f of atoms lies within R f^(1/3).
        center = d.median(0).values
        radius = torch.linalg.norm(d - center, dim=1)
        if len(d) > 64:
            core = float(torch.quantile(radius, self.core_quantile)) / self.core_quantile ** (1 / 3)
        else:
            core = float(radius.max())
        half = core + self.margin
        h = self.spacing
        # Mesh lattice anchored at integer multiples of h (fixed phase across replans).
        origin = torch.floor((center - half) / h - (-SUPPORT[0] + 1)) * h
        m = int(math.ceil(2 * half / h)) + ORDER + 4
        shape = (m, m, m)
        padded = tuple(fft_size(2 * x - 1) for x in shape)
        restored = self.box_state
        if restored is not None:
            if restored['n'] != len(d):
                raise ValueError('isolated mesh checkpoint atom count differs')
            if restored.get('_settings', {}).get('alpha', ALPHA) != self.alpha:
                raise ValueError('isolated solver setting changed on resume: alpha')
            for key, value in restored.get('_settings', {}).items():
                if getattr(self, key) != value:
                    raise ValueError(f'isolated solver setting changed on resume: {key}')
            origin = torch.tensor(restored['origin'], dtype=d.dtype, device=d.device)
            shape, padded = tuple(restored['shape']), tuple(restored['padded'])
            core, half = restored['core_radius'], restored['half_width']
        if math.prod(padded) > self.max_grid_points:
            raise MemoryError(f'mesh {padded} exceeds max_grid_points={self.max_grid_points}')
        dev, dt = d.device, torch.float64
        spectrum = self.kernel_spectrum(shape, padded, dev)
        offsets = torch.tensor(list(product(SUPPORT, repeat=3)), dtype=torch.int64, device=dev)
        delta = (offsets[:, None, :] - offsets[None, :, :]).to(dt) * h
        local = gaussian_kernel((delta ** 2).sum(-1), self.beta)[0]
        self.box = dict(origin=origin, shape=shape, padded=padded, spectrum=spectrum, offsets=offsets,
                        local=local, n=len(d), core_radius=core, half_width=half)
        self.replans += 1
        if restored is not None:
            self.replans = restored.get('_replans', 1)
            self.replan_refused = restored.get('_replan_refused', 0)
            self.box_state = None

    def kernel_spectrum(self, shape, padded, dev):
        dt, h = torch.float64, self.spacing
        axes = []
        for x, p in zip(shape, padded):
            a = torch.arange(p, dtype=dt, device=dev)
            axes.append(torch.where(a < x, a, a - p) * h)
        rr = (axes[0][:, None, None] ** 2 + axes[1][None, :, None] ** 2 + axes[2][None, None, :] ** 2).sqrt_()
        rr[0, 0, 0] = 1.0
        g = torch.erf(self.beta * rr) / rr
        g[0, 0, 0] = 2 * self.beta / math.sqrt(math.pi)
        del rr
        return torch.fft.rfftn(g)

    def inside(self, r):
        b = self.box
        cell = torch.floor((r - b['origin']) / self.spacing).to(torch.int64)
        m = torch.tensor(b['shape'], device=r.device)
        return ((cell + SUPPORT[0] >= 0) & (cell + SUPPORT[-1] <= m - 1)).all(1)

    # ---------------------------------------------------------------- mesh part
    def _nodes(self, r, *, derivatives=True):
        b = self.box
        u = (r - b['origin']) / self.spacing
        cell, w1, d1 = lagrange(u, self.spacing)
        o = b['offsets'] - SUPPORT[0]                      # 0..5 per axis
        f = [w1[:, o[:, a], a] for a in range(3)]           # (n,216)
        w = f[0] * f[1] * f[2]
        dw = torch.stack([d1[:, o[:, a], a] * f[(a + 1) % 3] * f[(a + 2) % 3] for a in range(3)], -1) if derivatives else None
        nodes = cell[:, None, :] + b['offsets'][None, :, :]
        P = b['padded']
        linear = (nodes[:, :, 0] * P[1] + nodes[:, :, 1]) * P[2] + nodes[:, :, 2]
        return linear, w, dw

    def mesh(self, r, q):
        b = self.box
        P = b['padded']
        rho = r.new_zeros(math.prod(P))
        for s in range(0, len(q), self.chunk):
            ids, w, _ = self._nodes(r[s:s + self.chunk], derivatives=False)
            rho.index_add_(0, ids.flatten(), (q[s:s + self.chunk, None] * w).flatten())
        if len(q):
            del ids, w, _
        spec = torch.fft.rfftn(rho.view(P))
        del rho
        spec.mul_(b['spectrum'])
        pot = torch.fft.irfftn(spec, s=P).flatten()
        del spec
        phi = torch.empty_like(q)
        force = torch.empty_like(r)
        for s in range(0, len(q), self.chunk):
            e = min(s + self.chunk, len(q))
            ids, w, dw = self._nodes(r[s:e])
            sampled = pot[ids]
            kw = w @ b['local']
            diag = (w * kw).sum(1)
            qq = q[s:e]
            phi[s:e] = COULOMB * ((w * sampled).sum(1) - qq * diag)
            force[s:e] = -COULOMB * qq[:, None] * (dw * sampled[:, :, None]).sum(1) \
                         + COULOMB * qq[:, None] ** 2 * (dw * kw[:, :, None]).sum(1)
        return phi, force

    # ---------------------------------------------------------------- near part
    def near(self, r, q):
        guards = dict(max_atoms=max(40000, len(q)), max_bins=50_000_000, max_occupancy=1 << 16,
                      max_adjacent_visits=1 << 20, max_total_visits=1 << 40)
        if self.near_backend == 'triton' and self.devices and len(self.devices) > 1:
            # receivers split across devices; every device bins all inside atoms (cheap) and owns a receiver block
            from concurrent.futures import ThreadPoolExecutor
            from erstream.solvers.freespace.near_triton import near_cuda
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=len(self.devices))
            W = len(self.devices); n = len(q)
            bounds = [n * w // W for w in range(W + 1)]
            def work(w):
                dev = self.devices[w]
                with torch.cuda.device(dev):
                    rd, qd = r.to(dev), q.to(dev)
                    recv = torch.arange(bounds[w], bounds[w + 1], device=dev)
                    _, p_, f_, st = near_cuda(rd, qd, self.cutoff, self.beta, alpha=self.alpha, block=self.block, receivers=recv, **guards)
                    torch.cuda.synchronize(dev)
                    return p_, f_, st
            if not getattr(self, '_near_warm', False):
                parts = [work(w) for w in range(W)]      # first call serial: Triton JIT/cache is not thread-safe
                self._near_warm = True
            else:
                parts = list(self._pool.map(work, range(W)))
            phi = torch.cat([p_.to(r.device) for p_, _, _ in parts]); force = torch.cat([f_.to(r.device) for _, f_, _ in parts])
            stats = dict(parts[0][2]); stats['directed_pairs'] = sum(int(s.get('directed_pairs', 0)) for _, _, s in parts)
        elif self.near_backend == 'triton':
            from erstream.solvers.freespace.near_triton import near_cuda
            _, phi, force, stats = near_cuda(r, q, self.cutoff, self.beta, alpha=self.alpha, block=self.block, **guards)
        else:
            from erstream.solvers.freespace.near_bins import near_cpu
            _, phi, force, stats = near_cpu(r, q, self.cutoff, self.beta, alpha=self.alpha, **guards)
        return phi, force, stats

    def _near_slab_work(self, r, q, devices):
        """Receivers split into x-slabs of equal count, one per device; each device bins only its slab
        receivers plus the sources within `cutoff` of the slab (exact: every pair < cutoff is present)."""
        from erstream.solvers.freespace.near_triton import near_cuda
        n = len(q); W = len(devices)
        order = torch.argsort(r[:, 0])
        xs = r[order, 0]
        bounds = [n * w // W for w in range(W + 1)]
        guards = dict(max_atoms=max(40000, n), max_bins=50_000_000, max_occupancy=1 << 16,
                      max_adjacent_visits=1 << 20, max_total_visits=1 << 40)
        jobs = []
        for w in range(W):
            lo, hi = bounds[w], bounds[w + 1]
            if hi <= lo:
                continue
            x0, x1 = xs[lo], xs[hi - 1]
            a = int(torch.searchsorted(xs, x0 - self.cutoff, right=False))
            b = int(torch.searchsorted(xs, x1 + self.cutoff, right=True))
            jobs.append((devices[w], order[a:b], lo - a, hi - a, order[lo:hi]))
        def work(job):
            dev, src, rl, rh, recv_global = job
            with torch.cuda.device(dev):
                rd = r[src].to(dev, non_blocking=True); qd = q[src].to(dev, non_blocking=True)
                recv = torch.arange(rl, rh, device=dev)
                _, p_, f_, st = near_cuda(rd, qd, self.cutoff, self.beta, alpha=self.alpha, block=self.block, receivers=recv, **guards)
                torch.cuda.synchronize(dev)
                return recv_global, p_, f_, st
        return jobs, work

    def near_slab(self, r, q, devices):
        from concurrent.futures import ThreadPoolExecutor
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=max(len(self.devices or []), len(devices)))
        jobs, work = self._near_slab_work(r, q, devices)
        if not getattr(self, '_slab_warm', False):
            parts = [work(j) for j in jobs]; self._slab_warm = True
        else:
            parts = list(self._pool.map(work, jobs))
        phi = torch.empty_like(q); force = torch.empty_like(r)
        pairs = 0
        for idx, p_, f_, st in parts:
            phi[idx] = p_.to(r.device); force[idx] = f_.to(r.device); pairs += int(st.get('directed_pairs', 0))
        return phi, force, dict(directed_pairs=pairs, slabs=len(parts))

    # ---------------------------------------------------------------- far part
    def far(self, r, q, targets, sources):
        """Exact erf(alpha r)/r from `sources` onto `targets` (index tensors), excluding identical atoms."""
        if len(targets) == 0 or len(sources) == 0:
            return q.new_zeros(len(targets)), r.new_zeros(len(targets), 3)
        if r.is_cuda and self.devices and len(self.devices) > 1 and getattr(self, 'far_multi', True):
            return self._far_multi(r, q, targets, sources)
        if r.is_cuda:
            from erstream.solvers.freespace.far_triton import pair_sum
            return pair_sum(r, q, targets, sources, self.alpha, COULOMB)
        phi = q.new_zeros(len(targets)); force = r.new_zeros(len(targets), 3)
        for k in range(0, len(targets), 256):
            t = targets[k:k + 256]
            d = r[t][:, None, :] - r[sources][None, :, :]
            r2 = (d ** 2).sum(-1)
            same = t[:, None] == sources[None, :]
            v, sl = gaussian_kernel(r2, self.alpha)
            v = torch.where(same, 0., v); sl = torch.where(same, 0., sl)
            phi[k:k + 256] = COULOMB * (v * q[sources][None, :]).sum(1)
            force[k:k + 256] = -COULOMB * q[t][:, None] * ((sl * q[sources][None, :])[:, :, None] * d).sum(1)
        return phi, force

    def _far_multi(self, r, q, targets, sources):
        """Split the larger of (targets, sources) across devices; partial sums are reduced on r.device.
        Splitting sources keeps every target's sum exact (sum of disjoint source blocks)."""
        from concurrent.futures import ThreadPoolExecutor
        from erstream.solvers.freespace.far_triton import pair_sum
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=len(self.devices))
        W = len(self.devices)
        split_src = len(sources) >= len(targets)
        big = sources if split_src else targets
        bounds = [len(big) * w // W for w in range(W + 1)]
        def work(w):
            dev = self.devices[w]
            with torch.cuda.device(dev):
                rd, qd = r.to(dev, non_blocking=True), q.to(dev, non_blocking=True)
                part = big[bounds[w]:bounds[w + 1]].to(dev)
                t_, s_ = (targets.to(dev), part) if split_src else (part, sources.to(dev))
                if len(t_) == 0 or len(s_) == 0:
                    return None
                p_, f_ = pair_sum(rd, qd, t_, s_, self.alpha, COULOMB)
                torch.cuda.synchronize(dev)
                return p_, f_
        if not getattr(self, '_far_warm', False):
            parts = [work(w) for w in range(W)]          # first call serial: Triton JIT/cache is not thread-safe
            self._far_warm = True
        else:
            parts = list(self._pool.map(work, range(W)))
        parts = [p for p in parts if p is not None]
        if split_src:
            phi = sum(p_.to(r.device) for p_, _ in parts); force = sum(f_.to(r.device) for _, f_ in parts)
        else:
            phi = torch.cat([p_.to(r.device) for p_, _ in parts]); force = torch.cat([f_.to(r.device) for _, f_ in parts])
        return phi, force

    # ---------------------------------------------------------------- full solve
    @torch.no_grad()
    def solve(self, r, q, profile=False):
        if r.dtype != torch.float64 or q.dtype != torch.float64:
            raise ValueError('FP64 positions and charges required')
        t0 = time.perf_counter()
        times = {}

        def tick(name):
            if profile:
                if r.is_cuda:
                    torch.cuda.synchronize()
                times[name] = time.perf_counter() - tick.t
                tick.t = time.perf_counter()
        tick.t = time.perf_counter()
        if self.box is None or self.box['n'] != len(q):
            self.box = None  # Different N cannot reuse the old spectrum. Retire before allocating its replacement.
            self.plan(r)
        inside = self.inside(r)
        n_out = int((~inside).sum())
        if n_out > self.max_outside_fraction * len(q):
            # Rebuild only if a new box actually brings atoms back (droplet drift/expansion);
            # a growing vapour population is kept on the exact far path instead of re-planning every step.
            old_box = self.box
            self.plan(r)
            trial = self.inside(r)
            if int((~trial).sum()) < 0.5 * n_out:
                inside, n_out = trial, int((~trial).sum())
            else:
                self.box = old_box
                self.replans -= 1
                self.replan_refused += 1
        C = torch.nonzero(inside).flatten()
        S = torch.nonzero(~inside).flatten()
        tick('plan')
        phi = torch.zeros_like(q)
        force = torch.zeros_like(r)
        rc, qc = r[C].contiguous(), q[C].contiguous()
        if getattr(self, 'near_mode', 'all') == 'slab_overlap' and self.devices and len(self.devices) > 2:
            # near field on devices 1..W-1 (x-slabs) while the mesh runs on device 0
            from concurrent.futures import ThreadPoolExecutor
            if getattr(self, '_ov_pool', None) is None:
                self._ov_pool = ThreadPoolExecutor(max_workers=1)
            near_devs = self.devices[1:]
            if not getattr(self, '_slab_warm', False):
                pn, fn, nstats = self.near_slab(rc, qc, near_devs)
                pm, fm = self.mesh(rc, qc)
            else:
                fut = self._ov_pool.submit(self.near_slab, rc, qc, near_devs)
                pm, fm = self.mesh(rc, qc)
                pn, fn, nstats = fut.result()
            tick('mesh'); tick('near')
        elif getattr(self, 'near_mode', 'all') == 'slab' and self.devices and len(self.devices) > 1:
            pm, fm = self.mesh(rc, qc)
            tick('mesh')
            pn, fn, nstats = self.near_slab(rc, qc, self.devices)
            tick('near')
        else:
            pm, fm = self.mesh(rc, qc)
            tick('mesh')
            pn, fn, nstats = self.near(rc, qc)
            tick('near')
        phi[C] = pm + pn
        force[C] = fm + fn
        if len(S):
            everyone = torch.arange(len(q), device=q.device)
            ps, fs = self.far(r, q, S, everyone)
            phi[S] += ps; force[S] += fs
            pc, fc = self.far(r, q, C, S)
            phi[C] += pc; force[C] += fc
        tick('far')
        self.last = dict(atoms=len(q), inside=len(C), outside=len(S), shape=self.box['shape'], replan_refused=self.replan_refused,
                         padded=self.box['padded'], replans=self.replans, core_radius_A=self.box['core_radius'],
                         near_directed_pairs=int(nstats.get('directed_pairs', -1)) if isinstance(nstats, dict) else -1,
                         seconds=times, wall_seconds=time.perf_counter() - t0)
        return phi, force
