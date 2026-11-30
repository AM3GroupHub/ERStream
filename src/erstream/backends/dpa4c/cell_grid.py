# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Explicit cell-grid planning and allocation-time plan/worker agreement.

Configuration is explicit; nothing is read from the environment. This controls cell counters only, never a neighbor/edge capacity.
"""
import hashlib
import math

import numpy as np

from .config import resolve_config

# The Toolkit-Ops estimator default. When the natural grid (face height /
# cutoff per axis) exceeds the cap, the producer halves every axis until it fits,
# which multiplies atoms per cell by 8 and the pair-candidate work by ~8. For
# condensed water at a 6 A cutoff that happens above ~10M atoms (82^3 cells).
DEPENDENCY_DEFAULT_CAP = 524288
# ERStream's ceiling: two int32 counters per cell, so at most 256 MiB of counters,
# reached only by a natural grid of 2^25 cells (~700M water atoms). Below it the
# grid is always the natural one, so cell occupancy stays size-independent.
DEFAULT_MAX_NBINS = 33554432
CELL_BIN_PROFILES = {'b200': DEFAULT_MAX_NBINS, 'rtx5090': DEFAULT_MAX_NBINS}


def grid_shape(widths, cutoff, cap, minimum=4, *, pbc=(True, True, True)):
    if type(cap) is not int or not 0 < cap < 2**31:
        raise ValueError('cell-bin cap must be a positive int32 integer')
    if type(minimum) is not int or minimum < 1:
        raise ValueError('minimum grid must be positive')
    if len(widths) != 3 or len(pbc) != 3 or not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError('invalid grid geometry/cutoff')
    if any(not math.isfinite(w) or w <= 0 for w in widths):
        raise ValueError('grid face widths must be finite and positive')
    dims = [max(int(min(w / cutoff, cap)), 1) for w in widths]
    for i in range(3):
        if pbc[i] or dims[i] > 1:
            while dims[i] < minimum:
                dims[i] *= 2
    natural = list(dims)
    if math.prod(dims) >= 2**63:
        raise OverflowError('natural cell-grid product exceeds producer int64 range')
    while math.prod(dims) > cap:
        dims = [max(n // 2, 1) for n in dims]
    return natural, dims


def effective_max_nbins(config=None):
    """The cell cap passed to the producer: explicit/profile value or ERStream's default."""
    config = resolve_config(config)
    return DEFAULT_MAX_NBINS if config.cell_list_max_nbins is None else config.cell_list_max_nbins


def plan_grid(cell, cutoff, *, config=None, pbc=(True, True, True), nodes=0):
    config = resolve_config(config)
    if hasattr(cell, 'detach'):
        if str(cell.dtype) != 'torch.float64':
            raise ValueError('cell-grid planning requires the frozen float64 producer geometry')
        cell = cell.detach().reshape(3,3).cpu().numpy()
    matrix = np.asarray(cell, dtype=np.float64).reshape(3,3)
    if not np.isfinite(matrix).all() or float(np.linalg.det(matrix)) <= 0:
        raise ValueError('positive finite cell volume required')
    if hasattr(pbc, 'detach'):
        pbc = pbc.detach().reshape(3).cpu().tolist()
    pbc = tuple(bool(v) for v in pbc)
    if type(nodes) is not int or nodes < 0:
        raise ValueError('invalid node count')
    # Match the producer's inverse-column face heights; determinant-based
    # arithmetic can round an exact tile boundary down by one cell.
    inverse_transpose = np.linalg.inv(matrix).T
    widths = [1.0 / float(np.linalg.norm(row)) for row in inverse_transpose]
    cap = effective_max_nbins(config)
    natural, actual = grid_shape(widths, float(cutoff), cap, pbc=pbc)
    count = math.prod(actual)
    radius = [0 if actual[i] == 1 and not pbc[i] else math.ceil(float(cutoff)*actual[i]/widths[i]) for i in range(3)]
    counter_bytes = 8 * count
    if config.cell_counter_budget_bytes is not None and counter_bytes > config.cell_counter_budget_bytes:
        raise ValueError('cell-counter byte budget exceeded before allocation')
    return dict(schema='erstream-dpa4c-cell-grid-v1', nodes=nodes, cutoff=float(cutoff),
        pbc=list(pbc), cell_sha256=hashlib.sha256(matrix.astype('<f8').tobytes()).hexdigest(),
        widths=widths, cell_bin_profile=config.cell_bin_profile,
        requested_max_nbins=config.cell_list_max_nbins, effective_max_nbins=cap,
        cap_origin='erstream-default' if config.cell_list_max_nbins is None else
            ('profile' if config.cell_bin_profile is not None else 'explicit'),
        coarsened=actual != natural,
        natural_grid=natural, actual_grid=actual, actual_cells=count, search_radius=radius,
        cell_counter_arrays=2, cell_counter_dtype='int32', cell_counter_bytes=counter_bytes,
        counter_budget_bytes=config.cell_counter_budget_bytes, toolkit_ops=config.toolkit_ops,
        grid_phase='allocation-estimate',
        scope='Allocation-time cell counters only; no neighbor truncation, cutoff, image or PME change')


def validate_grid_receipt(plan, worker, *, config=None):
    if plan.get('schema') != 'erstream-dpa4c-cell-grid-v1' or worker.get('schema') != plan['schema']:
        raise ValueError('unknown cell-grid receipt schema')
    keys = ('widths','cap_origin','coarsened','grid_phase','nodes','cutoff','pbc','cell_sha256','cell_bin_profile','requested_max_nbins',
            'effective_max_nbins','natural_grid','actual_grid','actual_cells','search_radius',
            'cell_counter_arrays','cell_counter_dtype','cell_counter_bytes','counter_budget_bytes','toolkit_ops')
    if any(plan.get(name) != worker.get(name) for name in keys):
        raise ValueError('cell-grid plan/worker agreement failed')
    if worker['actual_cells'] != math.prod(worker['actual_grid']) or worker['cell_counter_bytes'] != 8*worker['actual_cells']:
        raise ValueError('cell-grid count/counter receipt is inconsistent')
    if not 1 <= worker['actual_cells'] <= worker['effective_max_nbins']:
        raise ValueError('cell-grid cap exceeded')
    requested = worker['requested_max_nbins']
    effective = DEFAULT_MAX_NBINS if requested is None else requested
    natural, actual = grid_shape(worker['widths'], worker['cutoff'], effective, pbc=worker['pbc'])
    if (worker['effective_max_nbins'] != effective or worker['natural_grid'] != natural
            or worker['actual_grid'] != actual or worker.get('coarsened') != (actual != natural)):
        raise ValueError('cell-grid geometry/cap receipt is inconsistent')
    radius = [0 if actual[i] == 1 and not worker['pbc'][i] else
              math.ceil(worker['cutoff']*actual[i]/worker['widths'][i]) for i in range(3)]
    if worker['search_radius'] != radius:
        raise ValueError('cell-grid radius receipt is inconsistent')
    budget = worker['counter_budget_bytes']
    if budget is not None and worker['cell_counter_bytes'] > budget:
        raise ValueError('cell-counter receipt exceeds byte budget')
    if config is not None:
        config = resolve_config(config)
        if (worker['requested_max_nbins'] != config.cell_list_max_nbins
                or worker['cell_bin_profile'] != config.cell_bin_profile
                or worker['counter_budget_bytes'] != config.cell_counter_budget_bytes
                or worker['toolkit_ops'] != config.toolkit_ops):
            raise ValueError('cell-grid worker/config mismatch')
    return worker


def record_grid(nlist, box, *, config=None, actual_cells=None, radius=None, expected=None):
    config = resolve_config(config)
    plan = plan_grid(box, float(nlist.rcut), config=config, pbc=nlist._pbc, nodes=int(nlist.n_node))
    worker = dict(plan)
    worker['actual_cells'] = int(nlist._box_cells_est if actual_cells is None else actual_cells)
    worker['cell_counter_bytes'] = 8*worker['actual_cells']
    if radius is not None:
        worker['search_radius'] = [int(v) for v in (radius.detach().cpu().tolist() if hasattr(radius,'detach') else radius)]
    validate_grid_receipt(expected or plan, worker, config=config)
    return worker
