# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Gaussian value/slope kernels and the conservative finite-cutoff near term."""
import math
import torch

from erstream.solvers.freespace.solver import ALPHA


def gaussian_kernel(r2, alpha):
    """Return erf(alpha*r)/r and (d/dr kernel)/r with finite coincidence."""
    x = alpha**2 * r2
    small = x < 1e-4
    safe = r2.clamp_min(1e-12)
    radius = safe.sqrt()
    scale = 2*alpha/math.sqrt(math.pi)
    value = torch.erf(alpha*radius)/radius
    derivative = scale*torch.exp(-x)/safe-value/safe
    # Restrict polynomial argument to avoid inactive-branch overflow.
    y = x.clamp_max(1e-4)
    series = scale*(1-y/3+y*y/10-y**3/42+y**4/216)
    dseries = scale*alpha**2*(-2/3+2*y/5-y*y/7+y**3/27)
    return torch.where(small,series,value),torch.where(small,dseries,derivative)


def correction_kernel(r2, beta, alpha=ALPHA):
    """Finite Gaussian difference; erfc form avoids large-r cancellation."""
    safe = r2.clamp_min(1e-12)
    radius = safe.sqrt()
    value = (torch.erfc(beta*radius)-torch.erfc(alpha*radius))/radius
    slope = (2/math.sqrt(math.pi)*(alpha*torch.exp(-alpha**2*r2)
             -beta*torch.exp(-beta**2*r2))-value)/safe
    av,ad=gaussian_kernel(r2,alpha)
    bv,bd=gaussian_kernel(r2,beta)
    small=alpha**2*r2 < 1e-4
    return torch.where(small,av-bv,value),torch.where(small,ad-bd,slope)


def near_kernel(r2, beta, cutoff, alpha=ALPHA):
    """C2 near correction, including the derivative of its cutoff switch.

    The Gaussian difference is nonzero at any finite cutoff. Hard truncation
    therefore makes E discontinuous while the reported force omits its jump.
    Leave the inner 90% unchanged and switch the small tail to zero over the
    outer 10%. This is an explicit change to the split approximation, not to
    the exact isolated Hamiltonian. The CUDA receiver kernel mirrors it.
    """
    value, slope = correction_kernel(r2, beta, alpha)
    radius = r2.clamp_min(1e-30).sqrt()
    width = .1 * cutoff
    t = ((radius - .9 * cutoff) / width).clamp(0., 1.)
    switch = (1 - t).pow(3) * (1 + 3 * t + 6 * t.square())
    dswitch = -30 * t.square() * (1 - t).square() / width
    keep = r2 < cutoff * cutoff
    return (torch.where(keep, value * switch, 0.),
            torch.where(keep, slope * switch + value * dswitch / radius, 0.))
