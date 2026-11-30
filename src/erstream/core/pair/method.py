# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Z*(pair) evaluation method: a property of the model architecture.

There is one observable, Z*(pair) = q I + 1/2 (T + U), and two exact ways to
evaluate it, chosen by how far a raw charge can see:

``one_hop``
    Receiver-local raw charges (MACE-ER-T1; DPA4C-ER, whose descriptor is
    strictly local). d(sum_owned q~)/d v_e is the receiver's own gradient, so
    one charge VJP per tile and a signed half-scatter give the full nine-
    component tensor (``first_order.py``; DPA4C's native partitioned VJP).
``multi_hop``
    Raw charges that see beyond the first shell (MACE-ER-T2). Four centred VJPs
    for T and six symmetric second-order strain lanes for U (``born.py``;
    compiled epilogues for mixed T2). Exact for any receptive field.

The method is resolved once per engine by :func:`architecture` and every
execution mode (stored or streamed topology, every multi-GPU rank, the memory
calibration probe and the FP64 reference gate) runs that method. A mode that
cannot run it raises; nothing degrades silently.
"""

ONE_HOP = 'one_hop'
MULTI_HOP = 'multi_hop'
METHODS = (ONE_HOP, MULTI_HOP)
CHOICES = ('auto',) + METHODS
#: DPA4C-ER's method: its descriptor is strictly local, so every DPA4C path runs the one-hop half-scatter.
DPA4C = (ONE_HOP, 'DPA4C descriptor is strictly local: a raw charge sees only its own receiver edges (one hop)')


def canonical(name):
    """Validate a requested method ('auto' is kept and resolved from the architecture)."""
    if not isinstance(name, str) or name not in CHOICES:
        raise ValueError(f"pair_schedule must be one of 'auto', 'one_hop', 'multi_hop'; got {name!r}")
    return name


def architecture(engine):
    """Return ``(method, reason)`` for ``engine``'s architecture.

    MACE: the pinned receiver-local ``EngineModel`` whose declared and
    recomputed ``receptive_hops`` agree; one hop -> ``one_hop``, more ->
    ``multi_hop``. A declaration that no longer matches the model is refused:
    the tile halo is built from it, so no method would be exact. Engines whose
    receiver locality is not established run ``multi_hop`` (exact for any
    receptive field). Short-range models have no raw charges and no Z*; they
    carry ``multi_hop`` as the inert tile schedule.
    """
    if not getattr(engine, 'has_long_range', True):
        return MULTI_HOP, 'short-range model: no raw charges, no Z*(pair)'
    try:
        from mace_er.nvalchemi.model_api import EngineModel
    except ImportError:  # pragma: no cover - pinned engine always present for MACE
        EngineModel = None
    if EngineModel is None or type(engine) is not EngineModel:
        return MULTI_HOP, (f'{type(engine).__name__}: receiver locality not established; '
                           'multi-hop method (exact for any receptive field)')
    from mace_er.model.locality import receptive_hops
    declared, current = getattr(engine, 'receptive_hops', None), receptive_hops(engine.model)
    if declared != current:
        raise ValueError(f'engine declares receptive_hops={declared} but the current model has '
                         f'receptive_hops={current}; rebuild the engine after changing the model')
    if current == 1:
        return ONE_HOP, 'one-hop receiver-local model (receptive_hops == 1)'
    return MULTI_HOP, f'multi-hop model (receptive_hops={current})'


def require(method, engine):
    """Validate an explicit request against the architecture; return the canonical method."""
    method = canonical(method)
    # Every request validates the architecture: a stale receptive_hops declaration would give any method an
    # insufficient tile halo.
    native = architecture(engine)[0]
    if method == 'auto':
        return native
    if method == ONE_HOP:
        if not getattr(engine, 'has_long_range', True):
            raise ValueError('one_hop requires long-range raw charges')
        if native != ONE_HOP:
            raise ValueError(f'one_hop requires a receiver-local one-hop model '
                             f'(receptive_hops == 1, pinned EngineModel); this model: {architecture(engine)[1]}')
    return method


def resolve(engine, requested='auto'):
    """Resolve a request once: ``(method, reason)``.

    ``auto`` takes the architecture's method. An explicit request is validated
    (``one_hop`` on a multi-hop model raises) and recorded as such.
    """
    requested = canonical(requested)
    if requested == 'auto':
        return architecture(engine)
    method = require(requested, engine)
    native = architecture(engine)[0]
    if method == native:
        return method, 'explicit request (architecture method)'
    return method, f'explicit request (architecture method: {native})'


def refuse(mode, method, why):
    """Uniform error for an execution mode that cannot run ``method``."""
    return ValueError(f'{mode} cannot run the {method} Z*(pair) method: {why}')
