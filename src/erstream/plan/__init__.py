# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Structure-based cubic tile planner, using snapshot memory coefficients."""
import torch

PER_ATOM_BYTES = {'mixed': 0.5e6, 'fp64': 0.9e6}
FIXED_BYTES = 8e9
DEFAULT_SKIN = 2.0

def plan_tiles(positions, cell, *, rc, hops, skin, gpus, precision, pme_bytes=0.0, device=None, headroom=None,
               candidates=tuple(range(2, 25)), total_memory=None, compute_virial=False, isolated_kwargs=None, memory_model=None):
    """Fewest candidate tiles whose exact built topology and phase model fit.

    Uses checkpoint allocation coefficients when supplied, conservative fallback
    otherwise. Estimates are not a measured capacity guarantee.
    """
    from erstream.core.tiles import CellList, build_tile, PAD_NODES, PAD_EDGES
    dev = torch.device(device or 'cuda')
    r = torch.as_tensor(positions, dtype=torch.float64, device=dev)
    h = None if cell is None else torch.as_tensor(cell, dtype=torch.float64, device=dev)
    from .memory import fallback
    model = memory_model or fallback(precision)
    headroom = model.get('admission_fraction',.95) if headroom is None else headroom
    per_atom = model['tile_atom_bytes']
    total = total_memory if total_memory is not None else torch.cuda.get_device_properties(dev).total_memory
    cl = CellList(r, float(rc) + float(skin), h)
    loc = torch.full((len(r),), -1, dtype=torch.int64, device=dev)
    if h is not None:
        frac = r @ torch.linalg.inv(h); frac = frac - torch.floor(frac)
    else:
        frac = ((r - r.min(0).values) / (r.max(0).values - r.min(0).values).clamp_min(1e-9)).clamp(0, 1)
    isolated = isolated_memory(r, gpus=gpus, solver_kwargs=isolated_kwargs) if h is None else None
    solver_bytes = isolated['solver_bytes'] if isolated else float(pme_bytes)
    report = []
    from .resource import grid_tuple
    for K in candidates:
        grid = grid_tuple(K)
        if grid[0] * grid[1] * grid[2] < int(gpus):
            continue
        k = torch.tensor(grid, device=dev)
        idx = torch.minimum(torch.floor(frac * k).to(torch.int64), k - 1)
        key = (idx[:, 0] * grid[1] + idx[:, 1]) * grid[2] + idx[:, 2]
        order = torch.argsort(key); counts = torch.bincount(key, minlength=grid[0] * grid[1] * grid[2])
        peak = 0
        peak_edges = 0
        for owners in torch.split(order, counts.tolist()):
            if len(owners):
                tile = build_tile(cl, owners, int(hops), loc)
                peak = max(peak, len(tile.A))
                peak_edges = max(peak_edges, len(tile.s))
        # Bound the extra exposed vector cotangent, including dummy edges,
        # strained global coordinates and small local/reduced virial tensors.
        padded_edges = peak_edges + (int(hops) * PAD_EDGES if PAD_NODES else 0)
        virial_bytes = (padded_edges * 3 * 8 + len(r) * 3 * 8 + 3 * 9 * 8) if compute_virial else 0
        # Rank-owned persistent arrays are separate from the largest tile.
        solver_resident = isolated.get('persistent_bytes',0.) if isolated else 0.
        persistent = model['topology_bytes_per_owned_atom']*len(r)/int(gpus)+solver_resident
        need = (model['fixed_bytes'] + persistent + model['root_atom_bytes']*len(r) + max(
            peak*per_atom + peak_edges*model['edge_bytes'] + model.get('tile_fixed_bytes',0.) + virial_bytes, max(0.,solver_bytes-solver_resident)))*(1+model.get('allocator_fraction',0.))
        report.append(dict(tiles=K, peak_tile_atoms=int(peak), estimated_GB=round(need / 1e9, 1), virial_bytes=virial_bytes))
        if need <= headroom * total:
            return K, dict(choice=K, device_GB=round(total / 1e9, 1), headroom=headroom, candidates=report, isolated=isolated)
    raise RuntimeError(f'no tile count fits the device: {report}')


def isolated_memory(positions, *, gpus=1, solver_kwargs=None):
    """Conservative peak solver bytes per rank, including full real spread staging.

    This is an allocation model, not a measured capacity guarantee or cuFFT plan
    workspace bound. Shape follows FreeSpaceFFT.plan, including robust radius.
    """
    import math
    from erstream.solvers.freespace.fft_solver import ORDER, fft_size
    opts = dict(solver_kwargs or {})
    from erstream.solvers.freespace.solver import check_alpha
    check_alpha(opts.get('alpha', 0.6))
    n = len(positions)
    method = opts.get('method', 'auto')
    if method == 'exact' or (method == 'auto' and n <= opts.get('exact_threshold', 200_000)):
        return dict(method='exact', solver_bytes=128 * n + 80 * n * opts.get('exact_chunk', 128), padded=None)
    r = torch.as_tensor(positions, dtype=torch.float64)
    center = r.median(0).values
    radii = torch.linalg.norm(r - center, dim=1)
    quantile = opts.get('core_quantile', 0.95)
    core = float(torch.quantile(radii, quantile)) / quantile ** (1 / 3) if n > 64 else float(radii.max())
    from erstream.solvers.freespace.solver import split_settings
    _, spacing, _, margin = split_settings(opts.get('alpha', 0.6), opts.get('beta'),
                                            opts.get('spacing'), opts.get('cutoff'), opts.get('margin'))
    m = math.ceil(2 * (core + margin) / spacing) + ORDER + 4
    p = fft_size(2 * m - 1)
    padded = tuple(opts.get('box_state', {}).get('padded', (p, p, p)))
    # Restored segments keep the original solver lattice even after evaporation.
    if len(set(padded)) != 1:
        raise ValueError('isolated solver requires a cubic padded mesh')
    p = int(padded[0])
    if p ** 3 > opts.get('max_grid_points', 4_000_000_000):
        raise MemoryError(f'isolated padded mesh {(p, p, p)} exceeds max_grid_points')
    W = int(gpus)
    cx, cy = math.ceil(p / W), math.ceil(p / W)
    # Full spread + slab kernel construction, transposes, persistent spectrum,
    # FFT temporaries and workspace allowance; assignment (216 nodes per atom).
    grid = 8 * W * cx * p * p + 160 * W * cx * cy * (p // 2 + 1)
    if W == 1:
        grid = max(grid, 80 * p ** 3)
    scratch = min(n, opts.get('chunk', 131072)) * 216 * 96
    return dict(method='split', solver_bytes=grid + scratch + 256 * n, padded=(p, p, p),
                grid_bytes=grid, assignment_bytes=scratch, ranks=W,
                persistent_bytes=16*p*math.ceil(p/W)*(p//2+1)+216*216*8)
