# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Bounded representation menu with explicit native-capability rejection."""
from .lr_periodic_packet_backend import periodic_packet_strategy
from .lr_source_row_backend import SourceRowCudaInferenceLowering, SCHEDULE


def generate_periodic_geometry_strategies(base_strategy, *, include_retained=True, max_candidates=2):
    """Keep retained geometry available; add packets only for matching artifacts.

    This is model/resource candidate generation, not measured plan admission.
    Unsupported artifact ABIs retain the base alternative when requested.
    """
    if type(include_retained) is not bool or type(max_candidates) is not int or max_candidates < 1:
        raise ValueError('invalid geometry candidate budget')
    if type(base_strategy.lowering) is not SourceRowCudaInferenceLowering or base_strategy.recipe.get('execution_schedule') != SCHEDULE:
        raise ValueError('guarded source-row base required')
    generated = [base_strategy] if include_retained else []
    rejected = []
    if base_strategy.lowering.build.get('tile_device_vector_origin') is not True:
        rejected.append(dict(representation='periodic-packet-lanes', reason='device-origin native ABI required'))
    else:
        if len(generated)+1 > max_candidates:
            raise ValueError('geometry candidate budget exceeded')
        strategy = periodic_packet_strategy(base_strategy)
        from .lr_spatial_backend import sha
        name = 'src/erstream/backends/dpa4c/lr_periodic_packet_catalog.py'
        strategy.source_sha256[name] = sha(base_strategy.lowering.source_root/name)
        generated.append(strategy)
    return generated, dict(generated=[dict(name=s.name, implementation=s.recipe) for s in generated],
                           rejected=rejected,
                           scope='Bounded structural geometry menu; retained vectors remain available. Fidelity, replicated complete-step cost and memory admission are separate; no automatic production enablement.')
