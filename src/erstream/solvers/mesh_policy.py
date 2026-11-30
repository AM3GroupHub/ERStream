# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""PME mesh policies for the periodic solver.

``auto`` (default): ``model`` for fully periodic cells unless ``mesh_spacing`` is given explicitly, which selects
``spacing``. Slabs keep the ``spacing`` rule with the legacy 60/144 A when no spacing is given.

``spacing``: every axis ``ceil(|a_i| / mesh_spacing)``, rounded up to a 7-smooth size (the 0.1 release rule).

``model``: the mesh the model was trained with, resolved for the simulation cell by the mace-er d0403b1 rule
(``mace_er.lr.term.pme_mesh(..., follow=True)``; the mace-er ASE calculator's default ``mesh_follow_cell='once'``
and its MD engine use the same rule), from the checkpoint's ``lr_arguments['reciprocal']``:

* checkpoint ``mesh_spacing`` h: every axis ``ceil(L / h)``;
* checkpoint ``mesh_dimensions`` only (the training cell is not stored in the checkpoint): every axis
  ``max(m_trained, ceil(2 alpha L))``, i.e. the trained mesh for the training cell and a spacing no coarser than
  ``1/(2 alpha)`` for any larger cell;
* neither: ``ceil(L / min(1 A, 1/(2 alpha)))`` (mace-er ``default_mesh_spacing``);

and in every case at least ``ceil(2 alpha L)`` per axis, then rounded up to a 7-smooth size (never coarser).
Pass the training cell as ``{'reference_cell': h0}`` to reproduce the trained spacing exactly.

``{'reference_cell': h0}``: the checkpoint's resolved mesh for the reference cell ``h0`` (the ``model`` rule
applied to ``h0``) defines a per-axis spacing ``|a0_i| / m0_i``; the simulation cell gets
``ceil(|a_i| / spacing_i)`` per axis, then 7-smooth rounding. For a cell that repeats ``h0`` an integer number of
times along each axis this is exactly the reference mesh times the repeat
(``native_resolved_mesh_times_repeat_v1``).

Every policy is a function of the cell and the checkpoint only; no system-specific constants.
"""
from __future__ import annotations

import math

import numpy as np

POLICIES = ('auto', 'spacing', 'model')
LEGACY_SPACING = 60 / 144


def _lengths(cell):
    return np.linalg.norm(np.asarray(cell, dtype=float), axis=1)


def checkpoint_term(model):
    """Serialized checkpoint long-range term (alpha, mesh_spacing, mesh_dimensions, spline_order) or None."""
    term = getattr(model, 'long_range_energy', None)
    if term is None or getattr(term, 'method', None) != 'pme':
        return None
    dims = getattr(term, 'mesh_dimensions', None)
    return dict(alpha=float(term.alpha), mesh_spacing=getattr(term, 'mesh_spacing', None),
                mesh_dimensions=None if dims is None else [None if m is None else int(m) for m in dims],
                spline_order=int(term.spline_order))


def model_mesh(lengths, settings):
    from mace_er.lr.term import pme_mesh
    return tuple(int(m) for m in pme_mesh(tuple(float(x) for x in lengths), settings['alpha'],
                                          settings['mesh_spacing'], settings['mesh_dimensions'], True))


def validate(policy):
    if isinstance(policy, str):
        if policy not in POLICIES:
            raise ValueError(f'mesh_policy must be one of {POLICIES} or {{"reference_cell": 3x3}}')
        return policy
    if isinstance(policy, dict) and set(policy) == {'reference_cell'}:
        h0 = np.asarray(policy['reference_cell'], dtype=float)
        if h0.shape != (3, 3) or not np.isfinite(h0).all() or abs(np.linalg.det(h0)) <= 0:
            raise ValueError('mesh_policy reference_cell must be a finite nonsingular 3x3 cell')
        return dict(reference_cell=h0.tolist())
    raise ValueError(f'mesh_policy must be one of {POLICIES} or {{"reference_cell": 3x3}}')


def resolve(policy, cell, *, mesh_spacing, model=None, spline_order=None, periodic3d=True):
    """Return (mesh, record). ``record`` documents the policy for the evaluator plan."""
    from erstream.solvers.lean_pme import smooth_mesh
    policy = validate(policy)
    requested = policy
    if policy == 'auto':
        policy = 'spacing' if mesh_spacing is not None or not periodic3d or checkpoint_term(model) is None else 'model'
        if mesh_spacing is None and policy == 'spacing':
            mesh_spacing = LEGACY_SPACING
    lengths = _lengths(cell)
    if policy == 'spacing':
        if mesh_spacing is None:
            raise ValueError('mesh_policy=spacing requires mesh_spacing')
        mesh = smooth_mesh(np.ceil(lengths / mesh_spacing).astype(int))
        return mesh, dict(policy='spacing', requested=requested if isinstance(requested, str) else 'reference_cell',
                          mesh_spacing_A=float(mesh_spacing), mesh=list(mesh))
    settings = checkpoint_term(model)
    if settings is None:
        raise ValueError('mesh_policy model/reference_cell requires a checkpoint with a PME long-range term')
    if policy == 'model':
        raw = model_mesh(lengths, settings)
        source = ('checkpoint mesh_spacing' if settings['mesh_spacing'] is not None else
                  'checkpoint mesh_dimensions, floor ceil(2 alpha L)' if settings['mesh_dimensions'] is not None
                  and all(m is not None for m in settings['mesh_dimensions']) else 'alpha rule min(1 A, 1/(2 alpha))')
        record = dict(policy='model', requested=requested, rule='mace-er pme_mesh(follow=True)', resolved_from=source)
    else:
        h0 = np.asarray(policy['reference_cell'], dtype=float)
        base = model_mesh(_lengths(h0), settings)
        spacing = _lengths(h0) / np.asarray(base, dtype=float)
        raw = tuple(max(2, int(math.ceil(L / h - 1e-9))) for L, h in zip(lengths, spacing))
        record = dict(policy='reference_cell', rule='reference model mesh spacing |a0_i|/m0_i',
                      reference_cell=h0.tolist(), reference_mesh=list(base))
    mesh = smooth_mesh(raw)
    record.update(checkpoint=settings, unsmoothed_mesh=list(raw), mesh=list(mesh),
                  spacing_A=[float(L / m) for L, m in zip(lengths, mesh)])
    if spline_order is not None and int(spline_order) != settings['spline_order']:
        record['warning'] = (f'spline_order {int(spline_order)} differs from the checkpoint '
                             f'({settings["spline_order"]})')
    return mesh, record
