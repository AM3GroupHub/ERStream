# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Distinct model-independent allocation policy; existing costs are not reused."""
from contextlib import contextmanager
import importlib
from pathlib import Path

from .resources import source_file

from .lr_inference_executor import UnsupportedPlan
from .lr_graph_capacity_backend import CapacityGuardCudaInferenceLowering, SCHEDULE as BASE_SCHEDULE
from .lr_spatial_backend import sha

SCHEDULE = 'streamed-heads-periodic-packet-one-percent-edge-slack-v1'
SOURCE = 'src/erstream/backends/dpa4c/runtime_ops/dpa4clr_edge_slack.py'
BACKEND = 'src/erstream/backends/dpa4c/lr_edge_slack_backend.py'


class EdgeSlackCudaInferenceLowering(CapacityGuardCudaInferenceLowering):
    def _slack_guard(self, recipe):
        if recipe.get('execution_schedule') != SCHEDULE:
            return 'unsupported edge slack schedule'
        if recipe.get('effective_initial_edge_reserve_percent') != 1:
            return 'unsupported effective edge slack'
        if recipe.get('resource_passes', {}).get('initial_edge_reserve_percent') != 5:
            return 'edge slack requires the qualified 5% base pass'
        if recipe.get('edge_slack_source_sha256') != sha(self.source_root / SOURCE):
            return 'edge slack source changed'
        return None

    def eligible(self, workload, recipe):
        reason = self._slack_guard(recipe)
        return reason or super().eligible(workload, dict(recipe, execution_schedule=BASE_SCHEDULE))

    @contextmanager
    def activate(self, recipe):
        reason = self._slack_guard(recipe)
        if reason:
            raise UnsupportedPlan(reason)
        # Runtime helpers belong to this package.
        # Resolve runtime helpers through package imports.
        try:
            module = importlib.import_module('erstream.backends.dpa4c.runtime_ops.dpa4clr_edge_slack')
            if Path(module.__file__).resolve() != source_file(self.source_root, SOURCE):
                raise UnsupportedPlan('unexpected edge slack module')
            with module.one_percent_edge_slack() as slack:
                with super().activate(dict(recipe, execution_schedule=BASE_SCHEDULE)) as record:
                    record.update(recipe=dict(recipe), execution_schedule=SCHEDULE, edge_slack=slack)
                    yield record
        finally:
            pass  # Package imports leave interpreter search paths unchanged.


def edge_slack_strategy(base_strategy):
    from .lr_strategy_catalog import NativeStrategy
    base = base_strategy.lowering
    if type(base) is not CapacityGuardCudaInferenceLowering:
        raise ValueError('matching capacity-guard candidate required')
    if base_strategy.recipe.get('execution_schedule') != BASE_SCHEDULE:
        raise ValueError('matching capacity-guard schedule required')
    recipe = dict(base_strategy.recipe, execution_schedule=SCHEDULE,
                  effective_initial_edge_reserve_percent=1,
                  edge_slack_source_sha256=sha(base.source_root / SOURCE))
    lowering = EdgeSlackCudaInferenceLowering(base.evaluator, source_root=base.source_root,
        candidate=base.candidate, readout_build=base.readout_build, environment=base.environment,config=getattr(base,'config',None),
        output=base.output.with_name(base.output.name + '-edge-slack'))
    sources = dict(base_strategy.source_sha256)
    for name in (SOURCE, BACKEND):
        sources[name] = sha(base.source_root / name)
    return NativeStrategy(base_strategy.name + '-edge-slack', lowering, recipe, sources)
