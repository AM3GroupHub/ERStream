# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Bounded graph storage alternatives over the guarded phase-resource plan.

Candidates carry no predicted cost. Exact-workload fidelity and independent
whole-step measurements remain mandatory before measured-cache admission.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

from .lr_reciprocal_phase_backend import ReciprocalPhaseCudaInferenceLowering, SCHEDULE
from .lr_source_row_backend import source_row_strategy
from .lr_spatial_backend import sha
from .lr_strategy_catalog import NativeStrategy


@dataclass(frozen=True)
class GraphStoragePlan:
    endpoint_rows: str

    def validate(self):
        if self.endpoint_rows not in ('two-rows', 'source-row'):
            raise ValueError('unsupported graph storage representation')


DEFAULT_GRAPH_PLANS = (GraphStoragePlan('two-rows'), GraphStoragePlan('source-row'))


def generate_graph_resource_strategies(base_strategy, *, output,
                                       plans=DEFAULT_GRAPH_PLANS, max_candidates=2):
    options = tuple(plans)
    if type(max_candidates) is not int or max_candidates < 1 or not options or len(options) > max_candidates:
        raise ValueError('graph candidate budget exceeded')
    for option in options:
        if type(option) is not GraphStoragePlan:
            raise ValueError('explicit graph storage plans required')
        option.validate()
    if len(set(options)) != len(options):
        raise ValueError('duplicate graph storage plans')
    base = base_strategy.lowering
    if type(base) is not ReciprocalPhaseCudaInferenceLowering or base_strategy.recipe.get('execution_schedule') != SCHEDULE:
        raise ValueError('guarded reciprocal-phase resource base required')
    strategies = []
    for option in options:
        key = hashlib.sha256(json.dumps(asdict(option), sort_keys=True).encode()).hexdigest()
        isolated = ReciprocalPhaseCudaInferenceLowering(base.evaluator,
            source_root=base.source_root, candidate=base.candidate, readout_build=base.readout_build,
            environment=base.environment,config=getattr(base,'config',None), output=Path(output) / key)
        strategy = NativeStrategy(base_strategy.name, isolated,
                                  dict(base_strategy.recipe), dict(base_strategy.source_sha256))
        if option.endpoint_rows == 'source-row':
            strategy = source_row_strategy(strategy)
        strategy.name += '-graph-' + key[:16]
        name = 'src/erstream/backends/dpa4c/lr_graph_resource_catalog.py'
        strategy.source_sha256[name] = sha(base.source_root / name)
        strategies.append(strategy)
    return strategies, dict(generated=[dict(name=s.name, implementation=s.recipe,
        graph_storage=asdict(option), output=str(s.lowering.output))
        for s, option in zip(strategies, options)],
        scope='Bounded structural graph alternatives; source-only eligibility may reject explicit endpoint consumers; no automatic admission or cost estimate')
