# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Allocation probes and per-rank peak-memory accounting.

Each checkpoint is calibrated by a probe on the target GPU; global and solver
terms are analytical estimates unless a memory model supplies measured factors.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

VERSION = 2


def fallback(precision, born=False):
    return dict(version=VERSION, status='conservative unmeasured fallback',
                tile_atom_bytes=(500_000. if precision == 'mixed' else 900_000.)*(4 if born else 1),
                edge_bytes=128.*(4 if born else 1), topology_node_bytes=16., topology_edge_bytes=16.,
                topology_bytes_per_owned_atom=2064., tile_fixed_bytes=0., allocator_fraction=.03, admission_fraction=.95,
                fixed_bytes=8e9, root_atom_bytes=384. + (144. if born else 0.),
                worker_atom_bytes=192. + (144. if born else 0.), degree=128.)


def calibration_key(checkpoint_sha256, *, precision, head, gpu_name, born, cueq, boundary, topology_backend="auto",
                    zstar_method=None, kernels=()):
    """Cache key of a probe; ``zstar_method`` is the resolved Z*(pair) method the probe ran and
    ``kernels`` the optional kernels loaded with the probed model."""
    from erstream.core import tiles
    from erstream.models import loader, precision as precision_policy
    return hashlib.sha256(json.dumps(dict(version=VERSION, checkpoint=checkpoint_sha256,
        precision=precision, head=head, gpu_name=gpu_name, born=born, cueq=cueq, boundary=boundary,
        torch=torch.__version__, padding=[tiles.PAD_NODES,tiles.PAD_EDGES], topology_backend=topology_backend, zstar_method=zstar_method, **(dict(kernels=sorted(kernels)) if kernels else {}), source=hashlib.sha256(Path(__file__).read_bytes()+Path(tiles.__file__).read_bytes()+Path(loader.__file__).read_bytes()+Path(precision_policy.__file__).read_bytes()).hexdigest()),
        sort_keys=True).encode()).hexdigest()


def path_for(key):
    return Path(os.environ.get('ERS_CACHE_DIR', '~/.cache/erstream')).expanduser()/'memory'/f'{key}.json'


def load(key, atoms):
    """Saved estimate for ``key`` if it was measured on a system of at least ``atoms`` atoms, else None."""
    try:
        value = json.loads(path_for(key).read_text())
        required = ('tile_atom_bytes', 'edge_bytes', 'fixed_bytes', 'degree', 'topology_node_bytes',
                    'topology_edge_bytes', 'root_atom_bytes', 'worker_atom_bytes', 'topology_bytes_per_owned_atom', 'allocator_fraction', 'admission_fraction')
        if value['version'] != VERSION or value['key'] != key:
            return None
        if any(not math.isfinite(value[k]) or value[k] < 0 for k in required):
            return None
        if value.get('system_atoms', 0) < atoms:
            return None  # measured on a smaller system, or size not recorded: measure again
        if not value.get('reusable', True) or value['tile_atom_bytes'] + value.get('tile_owner_bytes', 0.) <= 0:
            return None  # no per-atom growth was resolved: measure again for this system
        return value
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save(key, value):
    if not value.get('reusable', True):
        return  # an upper bound for one small system, not a measured slope
    path = path_for(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as stream:
        json.dump(dict(value, key=key), stream)
        temp = stream.name
    os.replace(temp, path)


def fit(observations, base, *, safety=1.35):
    """Nonnegative slopes with an envelope over all measured samples.

    Correlated node/edge counts are common; retain a conservative edge floor
    and put residual allocation in the node coefficient rather than claim the
    individual slopes are independently identifiable.
    """
    model = dict(base)
    edge = base['edge_bytes']
    sizes = np.asarray([o['nodes'] for o in observations],dtype=float)
    active = np.asarray([o['active_bytes']-edge*o['edges'] for o in observations],dtype=float)
    owner = 0.
    if all('owners' in o for o in observations) and len(observations) >= 3:
        # Compact-tile probes: the Born pair response scales with owners, the network with tile nodes.
        # Nonnegative least squares on [owners, nodes, 1]; both slopes carry the safety factor.
        from scipy.optimize import nnls
        owners = np.asarray([o['owners'] for o in observations], dtype=float)
        scale = max(1., float(active.max()))
        coef, _ = nnls(np.stack([owners, sizes, np.ones_like(sizes)], axis=1), active/scale)
        owner, node = float(coef[0]*scale), float(coef[1]*scale)
    elif len(set(sizes)) > 1:
        # Padding/launch workspace is an intercept, not bytes times every node
        # at production N. Fit that slope rather than max(small-peak / nodes).
        node = max(0.,float(np.linalg.lstsq(np.stack([sizes,np.ones_like(sizes)],axis=1),active,rcond=None)[0][0]))
    else:
        node = max(0.,active[0]/max(1,sizes[0]))
    # Samples of a small system can be too similar to resolve any growth (slopes of zero). Charge all measured
    # workspace to the nodes: an upper bound for this system, not a slope to reuse for larger ones.
    reusable = bool(node + owner > 0)
    if not reusable:
        node = max(a/max(1., n) for a, n in zip(active, sizes))
        if node <= 0:
            node = max(o['active_bytes']/max(1, o['nodes']) for o in observations)
    # The measured slope replaces the unmeasured fallback (which bounds any checkpoint and overestimated
    # the measured Born tile workspace about 5-7x); the fixed term below keeps every sample enveloped.
    node = node*safety
    owner = owner*safety
    edge *= safety
    fixed = safety*max(0.,max(o['active_bytes']-owner*o.get('owners',0)-node*o['nodes']-edge*o['edges']
                              for o in observations))
    baseline = [o['baseline_bytes'] for o in observations if 'baseline_bytes' in o]
    if baseline:
        # Measured resident bytes before the tiles (weights, compiled constants); replaces the 8 GB fallback.
        model['fixed_bytes'] = safety*max(baseline)
    model.update(tile_atom_bytes=node, tile_owner_bytes=owner, tile_fixed_bytes=fixed, edge_bytes=edge,
                 degree=max(32., 1.25*max(o['edges']/max(1,o['nodes']) for o in observations)),
                 topology_bytes_per_owned_atom=max(256.,1.1*max(o['topology_bytes']/max(1,o['nodes']) for o in observations)),
                 topology_edge_bytes=max(8.,1.1*max((o['topology_bytes']-base['topology_node_bytes']*o['nodes'])/max(1,o['edges']) for o in observations)),
                 observations=observations, safety=safety, probe_completed=True, reusable=reusable, status='checkpoint tile probe; solver/global estimates analytical')
    return model


def compact_owners(positions, cell, count):
    """Indices of the ``count`` atoms nearest (Chebyshev, minimum image) to the box centre: a cube-like tile."""
    r = np.asarray(positions, dtype=float)
    if cell is None:
        d = np.abs(r - r.mean(0))
    else:
        h = np.asarray(cell, dtype=float)
        frac = r @ np.linalg.inv(h)
        delta = (frac - 0.5) - np.round(frac - 0.5)
        d = np.abs(delta) * np.linalg.norm(h, axis=1)
    key = d.max(1)
    count = min(int(count), len(r))
    return np.sort(np.argpartition(key, count - 1)[:count]) if count < len(r) else np.arange(len(r))


def probe(engine, positions, numbers, cell, *, precision, born=False, topology_backend='auto', sizes=(512, 2048, 8192),
          pair_schedule='auto'):
    """Bounded actual-checkpoint forward/backward samples on the home GPU.

    Each sample is one compact tile (the atoms nearest the box centre) of the actual structure with its full halo
    from the whole system, so owners, halo and edges have production proportions. Workspace is fitted on owners
    and tile nodes. This tests memory shapes, not a large-N capacity bound. The samples run the evaluator's
    resolved Z*(pair) method (``pair_schedule``; 'auto' = the model architecture's method).
    """
    from erstream.core.tiles import TileSet
    dev = next(engine.model.parameters()).device
    if dev.type != 'cuda':
        raise ValueError('memory allocation probe requires CUDA')
    base = fallback(precision, born)
    lookup = {int(z): i for i,z in enumerate(engine.model.atomic_numbers)}
    observations = []
    torch.cuda.synchronize(dev)
    resident_model = torch.cuda.memory_allocated(dev)  # weights and constants, before any system array
    r = torch.as_tensor(np.asarray(positions), dtype=torch.float64, device=dev)
    h = None if cell is None else torch.as_tensor(cell, dtype=r.dtype, device=dev)
    nt = torch.tensor([lookup[int(z)] for z in numbers], device=dev)
    for count in sorted(set(min(len(positions), n) for n in sizes)):
        own = torch.as_tensor(compact_owners(positions, cell, count), dtype=torch.int64, device=dev)
        ts = TileSet(engine, engine.get_rcut(), engine.receptive_hops, engine.has_long_range, topology_backend=topology_backend,
                     pair_schedule=pair_schedule)
        ts.nt = nt
        ts.rebuild(r, h, 2., [own], born)
        torch.cuda.synchronize(dev)
        resident = torch.cuda.memory_allocated(dev)        # includes the tile topology
        torch.cuda.reset_peak_memory_stats(dev)
        ts.pass1(r, born, False)
        force = torch.zeros_like(r)
        ts.pass2(torch.zeros(len(r), dtype=torch.float64, device=dev) if engine.has_long_range else None, force_out=force)
        torch.cuda.synchronize(dev)
        info = ts.info()
        # Whole-system scratch (cell list, force buffer) is O(N) and accounted as global arrays, not tile workspace.
        active = max(0, torch.cuda.max_memory_allocated(dev)-resident-force.numel()*8)
        observations.append(dict(owners=int(count), nodes=info['peak_tile_nodes'], edges=info['tile_edges'],
                                 active_bytes=active, topology_bytes=info['topo_bytes'], baseline_bytes=resident_model))
        del ts, own, force
    return dict(fit(observations, base), system_atoms=len(positions))


#: Bytes per atom of the per-call cell list and scratch of streamed topology (CellList x fp64, images k and
#: cell coordinates c int32, order int64, int32 tile-build scratch), and of the persistent owner partition.
STREAM_CELL_ATOM_BYTES = 3*8 + 3*4 + 3*4 + 8 + 4
STREAM_OWNER_ATOM_BYTES = 8


def rank_components(model, *, n_atoms, nodes, edges, groups, response, solver_bytes, virial_bytes=0, owners=None, solver_persistent_bytes=0, topology='stored'):
    out = []
    for rank, group in enumerate(groups):
        # Recompute has only one active tile, irrespective of tiles per rank.
        feature_nodes = max(nodes[t] for t in group)
        feature_edges = max(edges[t] for t in group)
        owned = sum(owners[t] for t in group) if owners is not None else n_atoms*len(group)/max(1,len(nodes))
        # The per-owned-atom term is calibrated at measured grids, whose summed tile nodes reach
        # topology_halo_ratio times the owned atoms. Each tile caches its own halo nodes and edges,
        # so halo duplicates beyond that covered ratio are charged explicitly; they grow with finer
        # grids at fixed ownership and largest tile.
        covered = model.get('topology_halo_ratio', 1.)*owned
        summed = sum(nodes[t] for t in group)
        halo_nodes = max(0., summed-covered)
        halo_edges = max(0., sum(edges[t] for t in group)*(halo_nodes/summed if summed else 0.))
        cached_topology = model.get('topology_node_bytes',16.)*halo_nodes+model.get('topology_edge_bytes',16.)*halo_edges
        retained = (sum(model['tile_atom_bytes']*nodes[t]+model.get('tile_owner_bytes',0.)*(owners[t] if owners is not None else 0)
                        +model['edge_bytes']*edges[t]+model.get('tile_fixed_bytes',0.) for t in group)
                    if response == 'retain' else 0.)
        if topology == 'stream':
            # Only owner partitions persist; one tile topology and the per-call cell list are live in the passes.
            # Retained graphs keep every tile topology of the rank alive until pass 2.
            live = [(nodes[t], edges[t]) for t in group] if response == 'retain' else [(feature_nodes, feature_edges)]
            stored = STREAM_OWNER_ATOM_BYTES*owned + STREAM_CELL_ATOM_BYTES*n_atoms + sum(
                model.get('topology_node_bytes',16.)*n + model.get('topology_edge_bytes',16.)*e for n, e in live)
        else:
            stored = model['topology_bytes_per_owned_atom']*owned+cached_topology
        feature_owners = max(owners[t] for t in group) if owners is not None else 0
        out.append(dict(fixed=model['fixed_bytes'], tile_fixed=model.get('tile_fixed_bytes',0.),
            tile_atoms=model['tile_atom_bytes']*feature_nodes + model.get('tile_owner_bytes',0.)*feature_owners,
            tile_edges=model['edge_bytes']*feature_edges,
            stored_topology=stored, retained_graphs=retained,
            retained_graph_min=min((model['tile_atom_bytes']*nodes[t]+model['edge_bytes']*edges[t]+model.get('tile_fixed_bytes',0.) for t in group),default=0.) if response=='retain' else 0.,
            allocator_fraction=model['allocator_fraction'],
            global_arrays=n_atoms*model['root_atom_bytes' if rank == 0 else 'worker_atom_bytes'],
            solver=max(0.,solver_bytes-solver_persistent_bytes), solver_persistent=solver_persistent_bytes, virial=virial_bytes))
    return out


def phase_peaks(components, response):
    base = components['fixed']+components['stored_topology']+components['global_arrays']+components.get('solver_persistent',0.)
    tile = components['tile_atoms']+components['tile_edges']+components['virial']+components.get('tile_fixed',0.)
    retained = components.get('retained_graphs',0.) if response == 'retain' else 0.
    fraction = components.get('allocator_fraction',0.)
    # The active tile's graph is already in its backward working set. Use
    # the smallest graph as a conservative exclusion for any execution order.
    other_graphs=max(0.,retained-components.get('retained_graph_min',0.))
    return dict(model=(base+tile+other_graphs)*(1+fraction),
                solver=(base+components['solver']+retained)*(1+fraction))


def solver_peak(model, ranks, analytical_bytes, *, real_mesh_bytes=None, compute_virial=False):
    """Solver peak, from measured factors if the memory model has them. These are force-only, so with
    the spectral virial the analytical estimate is kept whenever it is larger."""
    factor = model.get('solver_mesh_factors',{}).get(str(ranks))
    if factor is None or real_mesh_bytes is None:
        return analytical_bytes
    measured = factor*real_mesh_bytes
    return max(measured, analytical_bytes) if compute_virial else measured
