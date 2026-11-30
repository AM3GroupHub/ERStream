# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Bounded single-graph open-boundary CSR bins; no global atom-pair list.

CPU/CUDA torch construction. Guards count candidate visits (including self and
outside-cutoff candidates), before any near kernel launch. Dense bin metadata is
bounded independently from atom count. No GPU launch occurs in this CLI.
"""
from dataclasses import dataclass
import argparse
import json
import math

import torch

from erstream.solvers.freespace.solver import ALPHA, COULOMB, check_alpha
from erstream.solvers.freespace.split import near_kernel


@dataclass
class NearBins:
    atom_bins: torch.Tensor
    order: torch.Tensor
    offsets: torch.Tensor
    counts: torch.Tensor
    cell_min: tuple
    shape: tuple
    cutoff: float
    bin_width: float
    stats: dict


def build_bins(positions, cutoff, *, max_atoms=40000, max_bins=2_000_000,
               max_occupancy=4096, max_adjacent_visits=65536,
               max_total_visits=200_000_000):
    """CSR atoms in bins slightly wider than cutoff; fail closed on every work guard.

    Coordinates have fixed origin zero; negative bin coordinates are valid.
    Host scalar guard reads synchronize CUDA construction when needed. Bin
    occupancy is never truncated and no overflow silently drops neighbors.
    """
    if positions.device.type not in ('cpu', 'cuda') or positions.dtype != torch.float64:
        raise ValueError('CPU/CUDA FP64 positions required')
    if positions.ndim != 2 or positions.shape[1] != 3 or not 0 < len(positions) <= max_atoms:
        raise ValueError('Expected bounded nonempty positions (N,3)')
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError('Finite positive cutoff required')
    if any(not isinstance(x, int) or x < 1 for x in
           (max_atoms,max_bins,max_occupancy,max_adjacent_visits,max_total_visits)):
        raise ValueError('Positive integer work guards required')
    # Width margin exceeds two FP64 division-roundoff bounds at |r/width|
    # <=2**16 (2*eps*2**16 < 3e-11, versus margin 1e-10). This avoids
    # two-bin separation of physically admitted pairs at rounded boundaries.
    width = cutoff*(1+1.e-10)
    if not math.isfinite(width) or not width > cutoff:
        raise ValueError('Cutoff cannot form a finite strictly wider bin width')
    scaled = positions.detach()/width
    if not bool(torch.isfinite(scaled).all()) or bool((scaled.abs() > 2**16).any()):
        raise ValueError('Coordinates outside reliable finite bin indexing range')
    cells = torch.floor(scaled).to(torch.int64)
    low = cells.min(0).values
    shape = tuple(int(v) for v in cells.max(0).values-low+1)
    number = math.prod(shape)
    if number > max_bins:
        raise MemoryError(f'Bin count {number} exceeds cap {max_bins}')
    shifted = cells-low
    keys = (shifted[:,0]*shape[1]+shifted[:,1])*shape[2]+shifted[:,2]
    del cells, shifted, scaled
    counts = torch.bincount(keys, minlength=number)
    occupancy = int(counts.max())
    if occupancy > max_occupancy:
        raise MemoryError(f'Bin occupancy {occupancy} exceeds cap {max_occupancy}')
    grid = counts.reshape(shape)
    adjacent = torch.zeros_like(grid)
    # 27 bounded bin-array shifts, never an N by N atom array.
    for dx in (-1,0,1):
        for dy in (-1,0,1):
            for dz in (-1,0,1):
                dest, source = [], []
                for size, shift in zip(shape,(dx,dy,dz)):
                    dest.append(slice(max(0,-shift),min(size,size-shift)))
                    source.append(slice(max(0,shift),min(size,size+shift)))
                adjacent[tuple(dest)] += grid[tuple(source)]
    max_visits = int(adjacent[grid > 0].max())
    total_visits = int((adjacent*grid).sum())
    del adjacent, grid
    if max_visits > max_adjacent_visits or total_visits > max_total_visits:
        raise MemoryError(f'Candidate work exceeds caps: per receiver {max_visits}/{max_adjacent_visits}, total {total_visits}/{max_total_visits}')
    order = torch.argsort(keys, stable=True)
    # Retain exact original-atom keys (8N bytes). Receiver traversal must use
    # these same bins as CSR occupancy/work guards, not redivide coordinates.
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    return NearBins(keys, order, offsets, counts, tuple(int(v) for v in low), shape,
                    float(cutoff),width, dict(bin_width=width,scaled_coordinate_limit=2**16,atoms=len(positions), bins=number,
                    maximum_occupancy=occupancy, maximum_adjacent_visits=max_visits,
                    total_candidate_visits=total_visits, candidate_visits_include_self=True,
                    atom_bin_id_bytes=keys.numel()*keys.element_size(),
                    retained_csr_tensor_bytes=sum(t.numel()*t.element_size() for t in (keys,order,offsets,counts)),
                    receiver_bin_policy='stored original-atom IDs shared by guards and traversal',
                    construction_scratch_policy='bounded O(N+bins) torch arrays; allocator/sort workspace peak measured separately',
                    pair_policy='receiver-owned directed; no global pair list',
                    max_bins=max_bins,max_occupancy=max_occupancy,
                    max_adjacent_visits=max_adjacent_visits,max_total_visits=max_total_visits))


def receiver_chunks(positions, bins, chunk=128):
    """CPU reference iterator of (receiver, candidate sender vector), bounded.

    This API yields candidates; callers apply i!=j and strict radial cutoff.
    It is for tests and CPU controls, not GPU performance.
    """
    if positions.device.type != 'cpu' or bins.order.device.type != 'cpu':
        raise ValueError('CPU reference traversal requires CPU arrays')
    if not isinstance(chunk,int) or chunk < 1:
        raise ValueError('Positive integer chunk required')
    for i in range(len(positions)):
        flat = int(bins.atom_bins[i])
        cell = (flat//(bins.shape[1]*bins.shape[2]),
                (flat//bins.shape[2])%bins.shape[1],flat%bins.shape[2])
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                for dz in (-1,0,1):
                    c = (cell[0]+dx,cell[1]+dy,cell[2]+dz)
                    if any(v<0 or v>=s for v,s in zip(c,bins.shape)):
                        continue
                    key = (c[0]*bins.shape[1]+c[1])*bins.shape[2]+c[2]
                    begin,end = int(bins.offsets[key]),int(bins.offsets[key+1])
                    for start in range(begin,end,chunk):
                        yield i,bins.order[start:min(start+chunk,end)]


@torch.no_grad()
def near_cpu(positions, charges, cutoff, beta, *, chunk=128, alpha=ALPHA, **guards):
    """Receiver-owned CPU E/phi/F control; shares stable reference kernel."""
    alpha = check_alpha(alpha)
    if charges.shape != (len(positions),) or charges.dtype != torch.float64 or charges.device != positions.device:
        raise ValueError('Matching FP64 charges required')
    if not bool(torch.isfinite(charges).all()) or not math.isfinite(beta) or not 0 < beta < alpha:
        raise ValueError('Finite charges and 0 < beta < alpha required')
    bins = build_bins(positions,cutoff,**guards)
    phi,force = torch.zeros_like(charges),torch.zeros_like(positions)
    pairs = 0
    for i,js in receiver_chunks(positions,bins,chunk):
        delta = positions[i]-positions[js]
        r2 = (delta**2).sum(1)
        keep = (js != i) & (r2 < cutoff**2)
        js,delta,r2 = js[keep],delta[keep],r2[keep]
        value,slope = near_kernel(r2,beta,cutoff,alpha)
        phi[i] += COULOMB*(charges[js]*value).sum()
        force[i] -= COULOMB*charges[i]*(charges[js,None]*slope[:,None]*delta).sum(0)
        pairs += len(js)
    return .5*torch.dot(charges,phi),phi,force,dict(**bins.stats,directed_pairs=pairs)


@torch.no_grad()
def near_correction(positions,charges,cutoff=12.,beta=.25,*,backend='cpu',**options):
    """Common E/phi/F/stats entry; Triton is imported only for its CUDA path."""
    if backend=='cpu':
        return near_cpu(positions,charges,cutoff,beta,**options)
    if backend=='triton':
        from erstream.solvers.freespace.near_triton import near_cuda
        return near_cuda(positions,charges,cutoff,beta,**options)
    raise ValueError("backend must be 'cpu' or 'triton'")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    torch.set_num_threads(1)
    r=torch.tensor([[-12.1,.2,.3],[-.1,.2,.3],[-.1,.2,.3],[.3,1.7,-.9],[12.,.2,.3]],dtype=torch.float64)
    q=torch.tensor([.3,-.7,.2,.4,-.1],dtype=torch.float64)
    energy,phi,force,stats=near_cpu(r,q,12.,.25,chunk=2)
    er=q.new_zeros(()); pr=torch.zeros_like(q); fr=torch.zeros_like(r)
    for i in range(len(q)):
        for j in range(i):
            delta=r[i]-r[j]; r2=delta.square().sum()
            if r2 >= 12.**2: continue
            k,s=near_kernel(r2,.25,12.)
            er+=COULOMB*q[i]*q[j]*k
            pr[i]+=COULOMB*q[j]*k; pr[j]+=COULOMB*q[i]*k
            f=-COULOMB*q[i]*q[j]*s*delta
            fr[i]+=f; fr[j]-=f
    for a,b in ((energy,er),(phi,pr),(force,fr)):
        torch.testing.assert_close(a,b,rtol=1e-12,atol=1e-12)
    print(json.dumps(dict(status='CPU CSR near preflight passed',cuda_executed=False,stats=stats)))


if __name__=='__main__':
    main()
