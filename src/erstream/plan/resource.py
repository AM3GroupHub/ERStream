# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Phase-one resource search. Coefficients are estimates, never qualification."""
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import statistics
import tempfile
import time
import warnings

import numpy as np

from . import isolated_memory

SATURATION = {'B200': (50_000, 'to be measured')}


def saturation(gpu_name, override=None):
    if override is not None:
        if override < 1:
            raise ValueError('min_atoms_per_gpu must be positive')
        return int(override), 'user supplied'
    for name, value in SATURATION.items():
        if name in gpu_name.upper():
            return value
    return 50_000, 'uncalibrated conservative fallback; to be measured'


def grid_tuple(tiles):
    grid = (tiles,) * 3 if isinstance(tiles, int) else tuple(tiles)
    if len(grid) != 3 or any(int(k) != k or k < 1 for k in grid):
        raise ValueError('tiles must be a positive integer or three positive integers')
    return tuple(int(k) for k in grid)


def geometry(positions, cell, slab_axis=None):
    r = np.asarray(positions, dtype=float)
    if cell is not None:
        h = np.asarray(cell, dtype=float)
        inv = np.linalg.inv(h)
        frac, lengths = (r @ inv) % 1, 1 / np.linalg.norm(inv, axis=0)
        if slab_axis is not None:
            raw = (r @ inv)[:, slab_axis]
            extent = max(float(np.ptp(raw)), 1e-9)
            frac[:, slab_axis] = np.clip((raw - raw.min()) / extent, 0, 1)
            lengths[slab_axis] *= extent
        return frac, lengths
    lo = r.min(axis=0)
    lengths = np.maximum(np.ptp(r, axis=0), 1e-9)
    return np.clip((r - lo) / lengths, 0, 1), lengths


def prepare_statistics(positions, cell, slab_axis=None):
    frac, lengths = geometry(positions, cell, slab_axis)
    order = np.lexsort(frac.T[::-1])
    sample = frac[order[np.linspace(0,len(frac)-1,min(len(frac),4096),dtype=int)]]
    return frac, lengths, sample


class PlannerRefusal(RuntimeError):
    """Estimated capacity refusal, distinct from an executed CUDA OOM."""


class ProbeOOM(RuntimeError):
    """Executed candidate probes exhausted the capacity ladder with OOMs."""


def tile_statistics(positions, cell, grid, halo, *, prepared=None, slab_axis=None):
    """Count owners exactly, estimate expanded-box halos with a bounded spatial sample.

    Periodic image multiplicity is included conservatively. No neighbor graph is built.
    """
    frac, lengths, sample = prepared if prepared is not None else prepare_statistics(positions, cell, slab_axis)
    grid = np.array(grid)
    idx = np.minimum((frac * grid).astype(int), grid - 1)
    keys = (idx[:, 0] * grid[1] + idx[:, 1]) * grid[2] + idx[:, 2]
    unique, owners = np.unique(keys, return_counts=True)
    nodes = []
    for key, count in zip(unique, owners):
        ijk = np.array(np.unravel_index(key, tuple(grid)))
        center = (ijk + .5) / grid
        delta = np.abs(sample - center)
        if cell is not None:
            wrapped_delta = np.minimum(delta, 1 - delta)
            if slab_axis is not None:
                wrapped_delta[:, slab_axis] = delta[:, slab_axis]
            delta = wrapped_delta
        width = .5 / grid + halo / lengths
        estimate = math.ceil(np.count_nonzero(np.all(delta <= width, axis=1)) * len(frac) / len(sample))
        image_counts = np.maximum(1, np.ceil(2 * width))
        if slab_axis is not None:
            image_counts[slab_axis] = 1
        multiplier = int(np.prod(image_counts)) if cell is not None else 1
        nodes.append(max(int(count), estimate) * multiplier)
    return owners.tolist(), nodes


def balanced_assignment(costs, ranks, root_allowance=0.0):
    """Largest-cost-first with strided-protocol slot capacities (no empty padding)."""
    loads = [float(root_allowance)] + [0.] * (ranks - 1)
    capacity = [len(costs[r::ranks]) for r in range(ranks)]
    groups = [[] for _ in range(ranks)]
    for tile in sorted(range(len(costs)), key=lambda i: (-costs[i], i)):
        rank = min((r for r in range(ranks) if len(groups[r]) < capacity[r]), key=lambda r: (loads[r], r))
        groups[rank].append(tile)
        loads[rank] += costs[tile]
    return groups, loads


def candidate_grids(lengths, ranks):
    """Capacity ladder through 24/axis, with aspect-aware noncubic alternatives.

    Keep a bounded search (rather than 24**3 complete topology builds). Cubes
    cover every axis count; physical-aspect ladders avoid thin elongated tiles.
    """
    lengths = np.maximum(np.asarray(lengths, dtype=float), 1e-9)
    grids = {(k,k,k) for k in range(1,25) if k**3 >= ranks}
    for k in range(1,25):
        g = tuple(int(v) for v in np.maximum(1,np.ceil(k*lengths/max(lengths))))
        if math.prod(g) >= ranks:
            grids.add(g)
    for target in (ranks, ranks*2, ranks*4, ranks*8):
        options = []
        for g in itertools.product(range(1,min(24,target)+1),repeat=3):
            if target <= math.prod(g) <= max(target+2,int(target*1.3)):
                widths = lengths/g
                options.append((max(widths)/min(widths),math.prod(g),g))
        grids.update(x[2] for x in sorted(options)[:2])
    return sorted(grids,key=lambda g:(math.prod(g),g))


def candidate_owner_counts(n_atoms, lengths, ranks):
    """Owners-per-tile ladder of equal-count tile shapes: the tile counts of the grid ladder."""
    counts = sorted({math.prod(g) for g in candidate_grids(lengths, ranks)})
    return sorted({math.ceil(n_atoms / t) for t in counts if ranks <= t <= n_atoms}, reverse=True)


def generate_candidates(positions, cell, *, available, total_memory, gpu_name, rc, hops, skin=2.,
                        precision='mixed', pme_bytes=0., min_atoms_per_gpu=None, force_devices=False,
                        measured_tile_times=None, born=False, response_per_atom_bytes=None,
                        available_memory=None, reserve_bytes=0., objective='latency', replicas=1,
                        compute_virial=False, device=None, isolated_kwargs=None, memory_model=None, pme_mesh=None, grids=None, slab_axis=None, long_range=True, topology='stored',
                        tile_shape='grid', owner_counts=None):
    """Planner candidates. ``tile_shape='grid'`` searches tile grids (or ``grids``); ``'morton'``/``'rcb'`` search
    owners per tile (or ``owner_counts``) with the same tile-count ladder, memory model and cost model."""
    if not long_range and (available > 1 or born or slab_axis is not None):
        raise ValueError('short-range planner supports one device, no Born charges, and periodic or open boundaries')
    if not len(positions) or available < 1:
        raise ValueError('positive atom and device counts required')
    if objective not in ('latency', 'throughput', 'capacity') or replicas < 1:
        raise ValueError('objective must be latency/throughput/capacity and replicas must be positive')
    if topology not in ('stored', 'stream'):
        raise ValueError('topology must be stored or stream')
    from erstream.core.tile_shapes import TILE_SHAPES, ShapeStatistics, partition
    if tile_shape not in TILE_SHAPES:
        raise ValueError(f'tile_shape must be one of {TILE_SHAPES}')
    if tile_shape != 'grid' and (cell is None or slab_axis is not None or grids is not None):
        raise ValueError(f"tile_shape={tile_shape!r} plans fully periodic cells by owners per tile, not grids")
    if tile_shape == 'grid' and owner_counts is not None:
        raise ValueError("owner_counts applies to tile_shape='morton' or 'rcb'")
    # Streamed tiles hold the exact rc receptive field; stored tiles the rc + skin one.
    halo_reach = rc if topology == 'stream' else rc + skin
    objective = 'throughput' if replicas > 1 else objective
    threshold, provenance = saturation(gpu_name, min_atoms_per_gpu)
    if born and response_per_atom_bytes is None and memory_model is None:
        raise ValueError('automatic Born planning requires response_per_atom_bytes; forces coefficients do not bound Born')
    from .memory import fallback, rank_components, phase_peaks, solver_peak
    model = dict(memory_model or fallback(precision, born))
    if response_per_atom_bytes is not None:
        model['tile_atom_bytes'] = response_per_atom_bytes
    coefficient = model['tile_atom_bytes']
    owner_coefficient = model.get('tile_owner_bytes', 0.)
    if (coefficient < 0 or owner_coefficient < 0 or coefficient + owner_coefficient <= 0
            or not math.isfinite(coefficient + owner_coefficient)):
        raise ValueError('per-atom memory bound must be positive and finite')
    prepared = prepare_statistics(positions, cell, slab_axis)
    _, lengths, _ = prepared
    memories = [total_memory] * available if np.isscalar(total_memory) else list(total_memory)
    admission = model.get('admission_fraction',.95)
    limits = [admission*m for m in memories]
    if available_memory is not None:
        limits = [min(limit, free - reserve_bytes) for limit, free in zip(limits, available_memory)]
    # The exposed edge cotangent is not covered by force-only coefficients.
    # Count real candidate edges, including shape padding, as in plan_tiles.
    virial_by_grid = {}
    if compute_virial:
        if cell is None:
            raise ValueError('virial requires periodic boundaries')
        import torch
        from erstream.core.tiles import CellList, build_tile, PAD_NODES, PAD_EDGES
        r = torch.as_tensor(positions, dtype=torch.float64, device=device or 'cpu')
        h = torch.as_tensor(cell, dtype=r.dtype, device=r.device)
        cl = CellList(r, rc + skin, h)
        loc = torch.full((len(r),), -1, dtype=torch.int64, device=r.device)
        frac = (r @ torch.linalg.inv(h)) % 1
    candidates = []
    stats_cache = {}
    shape_stats = ShapeStatistics(positions, cell, hops * halo_reach, device) if tile_shape != 'grid' else None
    for ranks in range(1, available + 1):
        if force_devices and ranks != available:
            continue
        if objective == 'throughput' and not force_devices and ranks > 1 and len(positions) / ranks < threshold:
            continue
        isolated = isolated_memory(positions, gpus=ranks, solver_kwargs=isolated_kwargs) if cell is None and long_range else None
        solver_bytes = (isolated['solver_bytes'] if isolated else pme_bytes) if long_range else 0.
        solver_detail = None
        if pme_mesh is not None and ranks > 1:
            from erstream.solvers.dist_pme import memory_estimate
            solver_detail = memory_estimate(pme_mesh, ranks, compute_virial)
            solver_bytes = solver_detail['peak_bytes']
        solver_bytes = solver_peak(model,ranks,solver_bytes,real_mesh_bytes=8*math.prod(pme_mesh) if pme_mesh is not None else None,
                                   compute_virial=compute_virial)
        if tile_shape == 'grid':
            layouts = grids if grids is not None else candidate_grids(lengths, ranks)
        else:
            layouts = owner_counts if owner_counts is not None else candidate_owner_counts(len(positions), lengths, ranks)
        for grid in layouts:
            virial_bytes = 0
            if compute_virial:
                if grid not in virial_by_grid:
                    if tile_shape == 'grid':
                        k = torch.tensor(grid, device=r.device)
                        idx = torch.minimum((frac * k).to(torch.int64), k - 1)
                        keys = (idx[:, 0] * grid[1] + idx[:, 1]) * grid[2] + idx[:, 2]
                        order = torch.argsort(keys)
                        counts = torch.bincount(keys, minlength=math.prod(grid)).tolist()
                    else:
                        order, counts = partition(tile_shape, r, h, grid)
                    peak_edges = max(len(build_tile(cl, own, hops, loc).s)
                                     for own in torch.split(order, counts) if len(own))
                    padded_edges = peak_edges + (hops * PAD_EDGES if PAD_NODES else 0)
                    virial_by_grid[grid] = padded_edges * 3 * 8 + len(r) * 3 * 8 + 3 * 9 * 8
                virial_bytes = virial_by_grid[grid]
            if grid not in stats_cache:
                stats_cache[grid] = (tile_statistics(positions, cell, grid, hops * halo_reach, prepared=prepared, slab_axis=slab_axis)
                                     if tile_shape == 'grid' else shape_stats(tile_shape, grid))
            owners, nodes = stats_cache[grid]
            if len(owners) < ranks:
                continue
            costs = [float(o+n+n*model['degree']/32.) for o,n in zip(owners,nodes)]
            measured = (measured_tile_times or {}).get(tuple(grid)) if tile_shape == 'grid' else None
            if measured is not None:
                if len(measured) != len(costs) or any(t <= 0 for t in measured):
                    raise ValueError('measured tile times must be positive and match nonempty tiles')
                costs = list(measured)
            baseline,_ = balanced_assignment([o+n for o,n in zip(owners,nodes)],ranks,sum(o+n for o,n in zip(owners,nodes))*.05)
            groups,loads = balanced_assignment(costs,ranks,sum(costs)*.05)
            from .speed import capacity_safe
            if tile_shape != 'grid':
                # Equal-count tiles run in the strided order tiles[d::W]; model that assignment.
                groups=[list(range(rank,len(owners),ranks)) for rank in range(ranks)]
                loads=[sum(costs[t] for t in g)+(sum(costs)*.05 if rank==0 else 0.) for rank,g in enumerate(groups)]
            elif not capacity_safe(groups,baseline,owners,nodes,[n*model['degree'] for n in nodes],retain=True):
                groups=baseline
                loads=[sum(costs[t] for t in g)+(sum(costs)*.05 if rank==0 else 0.) for rank,g in enumerate(groups)]
            overhead=5e-6 if measured is not None else 128.
            loads=[load+len(group)*overhead for load,group in zip(loads,groups)]
            for response in ('recompute', 'retain'):
                edges = [math.ceil(n*model['degree']) for n in nodes]
                components = rank_components(model, n_atoms=len(positions), nodes=nodes, edges=edges,
                                             groups=groups, response=response, solver_bytes=solver_bytes, virial_bytes=virial_bytes, owners=owners,
                                             solver_persistent_bytes=isolated.get('persistent_bytes',0.) if isolated else 0.,
                                             topology=topology)
                phase_memory = [phase_peaks(c,response) for c in components]
                peak = [max(c.values()) for c in phase_memory]
                from .speed import policies, imbalance
                speed = policies(dict(response=response,estimated_peak_bytes=peak),memories,model)
                choice_limits = [min(limit,.8*m) for limit,m in zip(limits,memories)] if response == 'retain' else limits
                feasible = all(b <= limit for b,limit in zip(peak,choice_limits))
                if response == 'retain' and not speed['retain_admitted']:
                    feasible = False
                score = max(loads)*(1. if response=='retain' else 1.25)
                layout = (dict(grid=list(grid)) if tile_shape == 'grid' else
                          dict(grid=None, owners_per_tile=int(grid), tiles=len(owners)))
                candidates.append(dict(devices=ranks, **layout, tile_shape=tile_shape, response=response, assignment=groups, speed_policy=speed, predicted_imbalance=imbalance(loads),
                                       isolated=isolated, solver_bytes=solver_bytes, solver_detail=solver_detail, memory_components=components, phase_estimated_peaks_bytes=phase_memory,
                                       rejection_reasons=(['retain requires calibrated memory below 80%'] if response=='retain' and not speed['retain_admitted'] else [])+[f'rank {i}: estimated {b:.0f} bytes exceeds limit {limit:.0f}' for i,(b,limit) in enumerate(zip(peak,choice_limits)) if b>limit], owners=owners, halo_nodes=[n-o for n, o in zip(nodes, owners)], costs=costs,
                                       rank_costs=loads,predicted_max_rank_cost=max(loads),cost_units='seconds' if measured is not None else 'work units', estimated_peak_bytes=peak, virial_bytes=virial_bytes, latency_score=score,
                                       score=(score * ranks if objective == 'throughput' else
                                              max(peak) / min(choice_limits) if objective == 'capacity' else score), feasible=feasible,
                                       cost_source='measured tile times' if measured else 'owners + sampled halo + edges'))
    return dict(candidates=candidates, topology=topology, tile_shape=tile_shape, long_range=bool(long_range), compute_virial=bool(compute_virial), objective=objective, saturation_applied=objective == 'throughput' and not force_devices,
                min_atoms_per_gpu=threshold, saturation_status=provenance,
                memory_headroom=admission, memory_limits_bytes=limits, memory_model=model, max_tiles_per_axis=24, estimate_status=model['status']+'; sampled box halo estimate',
                graphs=False, graphs_reason='capture-safe stable response shapes not qualified',
                cache_hit=False, probe_timings=[])


def cache_key(gpu_name, checkpoint_sha256, boundary, n_atoms, mode, precision, devices, **fingerprint):
    payload = dict(version=2, gpu_name=gpu_name, checkpoint_sha256=checkpoint_sha256, boundary=boundary,
                   n_bucket=int(math.log2(max(1, n_atoms))), mode=mode, precision=precision,
                   devices=list(devices), fingerprint=fingerprint)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def checkpoint_hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def cache_path(key):
    return Path(os.environ.get('ERS_CACHE_DIR', '~/.cache/erstream')).expanduser() / 'planner' / (key + '.json')


def choose(report, *, planner='auto', key=None, measure=None, calls=3):
    """measure(candidate, warmups, calls) returns completed-call seconds."""
    if planner not in ('auto', 'model', 'probe') or calls < 1:
        raise ValueError('planner must be auto/model/probe and probe_calls must be positive')
    feasible = sorted((c for c in report['candidates'] if c['feasible']),
                      key=lambda c: (c['score'], max(c['estimated_peak_bytes']), c['devices']))
    if not feasible:
        layout = 'grid' if report.get('tile_shape', 'grid') == 'grid' else f"{report['tile_shape']} owners-per-tile choice"
        raise PlannerRefusal(f'resource planner infeasible: no {layout} in the capacity ladder (up to 24/axis) fits; '+
            '; '.join(dict.fromkeys(reason for c in sorted(report['candidates'],key=lambda c:max(c['estimated_peak_bytes']))[:3]
                                   for reason in c.get('rejection_reasons', ['memory/saturation constraints']))))
    path = cache_path(key) if key else None
    report['cache_path'] = str(path) if path else None
    cached = None
    if path and planner == 'auto':
        try:
            cached = json.loads(path.read_text())
        except FileNotFoundError:
            report['cache_miss_reason'] = 'cache file absent'
        except (OSError, ValueError) as exc:
            report['cache_miss_reason'] = f'cache read failed: {exc}'
    if isinstance(cached, dict):
        previous = cached.get('choice', {})
        if not isinstance(previous, dict):
            previous = {}
        match = next((c for c in feasible if all(c.get(k) == previous.get(k) for k in ('grid', 'devices', 'response', 'owners_per_tile'))), None)
        if match is not None:
            if 'tile_history' in previous:
                match['tile_history']=previous['tile_history']
            report['cache_compatible'] = True
            median = cached.get('median_seconds', 0)
            validations = []
            valid = measure is None or not median  # Model fallback caches have no timing baseline.
            if measure is not None and median:
                for _ in range(2):
                    try:
                        samples = measure(match, 2, calls)
                        observation = statistics.median(samples)
                        if not samples or any(not math.isfinite(t) or t <= 0 for t in samples):
                            raise ValueError('invalid cache validation samples')
                        validations.append(dict(samples_seconds=samples, median_seconds=observation))
                        if abs(observation / median - 1) <= .1:
                            valid = True
                            break
                    except Exception as exc:
                        validations.append(dict(error=str(exc)))
                        break
            report['cache_validation'] = validations
            if valid:
                report.pop('cache_miss_reason', None)
                report.update(choice=match, cache_hit=True, cache_key=key, planner=planner,
                              probe_timings=cached.get('probe_timings', []))
                if cached.get('probe_fallback'):
                    report['probe_fallback'] = True
                    report['warnings'] = cached.get('warnings', [])
                return report
            report['cache_miss_reason'] = 'cache validation failed or sustained latency drift above 10%'
        else:
            report['cache_miss_reason'] = 'cached choice no longer feasible'
    chosen = feasible[0]
    if planner != 'model' and measure is not None:
        # Latency searches must test the high-GPU end even when a heuristic favors W=1.
        shortlist = [chosen]
        largest = max(c['devices'] for c in feasible)
        high = next(c for c in feasible if c['devices'] == largest)
        if high not in shortlist:
            shortlist.append(high)
        alternative = next((c for c in feasible if c['devices'] != chosen['devices'] and c not in shortlist), None)
        if alternative is not None:
            shortlist.append(alternative)
        shortlist.extend(c for c in feasible if c not in shortlist)
        from torch.cuda import OutOfMemoryError
        errors = []
        for index, candidate in enumerate(shortlist):
            if index >= 3 and any('median_seconds' in t for t in report['probe_timings']):
                break
            try:
                samples = measure(candidate, 2, calls)
                if not samples or any(not math.isfinite(t) or t <= 0 for t in samples):
                    raise ValueError('invalid completed-call timing')
                uncertain = len(samples) > 1 and statistics.pstdev(samples) / statistics.mean(samples) > .05
                if uncertain:
                    samples += measure(candidate, 0, calls)
                report['probe_timings'].append(dict(config=candidate, samples_seconds=samples,
                                                     median_seconds=statistics.median(samples), uncertain=uncertain))
            except Exception as exc:
                kind = ('planner_refusal' if isinstance(exc, PlannerRefusal) else
                        'oom' if isinstance(exc, OutOfMemoryError)
                        or any(tag in str(exc).lower() for tag in ('oom', 'out of memory')) else 'error')
                if kind == 'error':
                    errors.append(exc)
                report['probe_timings'].append(dict(config=candidate, error=str(exc), failure_kind=kind))
        passed = [t for t in report['probe_timings'] if 'median_seconds' in t]
        if errors:
            # Not a capacity limit: a probe that crashed would crash the chosen run too.
            message = f'{len(errors)} resource planner probe(s) failed with errors: {errors[0]!r}'
            if not passed:
                raise RuntimeError(message) from errors[0]
            warnings.warn(message, RuntimeWarning, stacklevel=2)
            report.setdefault('warnings', []).append(message)
        if not passed:
            if report['probe_timings'] and all(any(tag in t.get('error','').lower() for tag in ('oom', 'out of memory', 'memory limit')) for t in report['probe_timings']):
                kind = ProbeOOM if any(t.get('failure_kind') == 'oom' for t in report['probe_timings']) else PlannerRefusal
                raise kind('all memory-feasible grids failed executed memory probes: '+str(report['probe_timings'][-1]['error']))
            message = 'all resource planner probes refused; using feasible model choice (unmeasured)'
            warnings.warn(message, RuntimeWarning, stacklevel=2)
            report.setdefault('warnings', []).append(message)
            report['probe_fallback'] = True
        else:
            if report.get('objective') == 'capacity':
                # Capacity ranks executed candidates by memory headroom; time only breaks ties.
                best = min(passed, key=lambda t: (t['config']['score'], t['median_seconds']))
            else:
                best = min(passed, key=lambda t: (t['median_seconds'] *
                           (t['config']['devices'] if report.get('objective') == 'throughput' else 1),
                           max(t['config']['estimated_peak_bytes'])))
            chosen = best['config']
            report['median_seconds'] = best['median_seconds']
    elif planner == 'probe':
        raise ValueError('planner=probe requires a measurement callback')
    report.update(choice=chosen, cache_key=key, planner=planner)
    if path and report['probe_timings']:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
            json.dump(report, stream)
            temporary = stream.name
        os.replace(temporary, path)
    return report


def timed_calls(ev, atoms, warmups, calls):
    import torch
    r = torch.as_tensor(atoms.positions, dtype=torch.float64, device=ev.home)
    def sync():
        for dev in getattr(ev, 'planner_devices', [str(ev.home)]):
            if dev.startswith('cuda'):
                torch.cuda.synchronize(dev)
    samples = []
    for i in range(warmups + calls):
        sync()
        start = time.perf_counter()
        ev(r + (i % 2) * 1e-6)
        sync()
        if i >= warmups:
            samples.append(time.perf_counter() - start)
    return samples


def owner_keys(tiles,r,cell,grid,slab_axis=None):
    """Stable spatial-bin IDs, independent of rank order and atom permutation."""
    import torch
    if not tiles:
        return []
    anchor=r[torch.stack([t[0] for t in tiles])]
    if cell is not None:
        frac=(anchor@torch.linalg.inv(cell)) % 1
    else:
        frac=((anchor-r.min(0).values)/(r.max(0).values-r.min(0).values).clamp_min(1e-9)).clamp(0,1)
    if slab_axis is not None:
        from erstream.core.slab import slab_fractional
        frac = slab_fractional(r, cell, slab_axis)[torch.stack([t[0] for t in tiles])]
    k=torch.tensor(grid,device=r.device)
    idx=torch.minimum((frac*k).long(),k-1)
    return ((idx[:,0]*grid[1]+idx[:,1])*grid[2]+idx[:,2]).tolist()


def balance_tiles(tiles, r, cell, grid, halo, ranks, measured=None, *, backend=None):
    """LPT using last built node/edge counts or observed times, at rebuilds only.

    No second topology build, edge migration, graph duplication or larger root
    allocation is introduced for balancing. Unsafe proposals retain the frozen
    baseline assignment.
    """
    from .speed import capacity_safe, imbalance, structural
    axis = getattr(backend, 'slab_axis', None)
    prepared = prepare_statistics(r.detach().cpu().numpy(), None if cell is None else cell.detach().cpu().numpy(), axis) if axis is not None else None
    owners,nodes=tile_statistics(r.detach().cpu().numpy(),None if cell is None else cell.detach().cpu().numpy(),grid,halo,prepared=prepared,slab_axis=axis)
    baseline,_=balanced_assignment([o+n for o,n in zip(owners,nodes)],ranks,sum(o+n for o,n in zip(owners,nodes))*.05)
    keys=owner_keys(tiles,r,cell,grid,axis)
    history=getattr(backend,'tile_cost_history',{})
    scale=sum(m['cost'] for m in history.values())/sum(structural(m) for m in history.values()) if history else 1.
    metrics=[history.get(key,dict(owners=o,nodes=n,edges=n*128)) for key,o,n in zip(keys,owners,nodes)]
    costs=list(measured) if measured is not None else [history[key]['cost'] if key in history else structural(m)*scale for key,m in zip(keys,metrics)]
    groups,_=balanced_assignment(costs,ranks,sum(costs)*.05)
    accepted=capacity_safe(groups,baseline,owners,nodes,[n*128 for n in nodes],retain=getattr(backend,'single_forward',False))
    accepted = accepted and capacity_safe(groups,baseline,owners,[m['nodes'] for m in metrics],
                                            [m['edges'] for m in metrics],retain=getattr(backend,'single_forward',False))
    if not accepted:
        groups=baseline
    loads=[sum(costs[t] for t in group) for group in groups]
    if backend is not None:
        backend.balance_prediction=dict(source='measured tile times' if measured is not None else 'built tile metrics/times' if history else 'sampled nodes/edges',
            imbalance=imbalance(loads),assignment=[[keys[t] for t in g] for g in groups],capacity_guard_passed=accepted)
        if hasattr(backend,'plan_sink'):
            backend.plan_sink['predicted_imbalance']=backend.balance_prediction
    return [tiles[groups[rank][j]] for j in range(max(map(len,groups))) for rank in range(ranks) if j<len(groups[rank])]
