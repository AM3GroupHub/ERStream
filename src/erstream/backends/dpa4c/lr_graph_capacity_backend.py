# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Explicit representation guard for the public periodic inference strategy."""
from contextlib import contextmanager
import importlib
from pathlib import Path

from .resources import source_file

from .lr_inference_executor import UnsupportedPlan
from .lr_periodic_packet_backend import PeriodicPacketCudaInferenceLowering, SCHEDULE as BASE_SCHEDULE
from .lr_spatial_backend import sha

SCHEDULE = 'streamed-heads-periodic-packet-int32-capacity-guard-v1'
SOURCE = 'src/erstream/backends/dpa4c/runtime_ops/dpa4clr_graph_capacity_guard.py'
BACKEND = 'src/erstream/backends/dpa4c/lr_graph_capacity_backend.py'


class CapacityGuardCudaInferenceLowering(PeriodicPacketCudaInferenceLowering):
    def _capacity_guard(self, recipe):
        if recipe.get('execution_schedule') != SCHEDULE:
            return 'unsupported graph capacity guard schedule'
        if recipe.get('edge_slot_limit_exclusive') != 2**31:
            return 'unsupported graph capacity representation limit'
        if recipe.get('graph_capacity_source_sha256') != sha(self.source_root / SOURCE):
            return 'graph capacity guard source changed'
        return None

    def eligible(self, workload, recipe):
        reason = self._capacity_guard(recipe)
        return reason or super().eligible(workload, dict(recipe, execution_schedule=BASE_SCHEDULE))

    @contextmanager
    def activate(self, recipe):
        reason = self._capacity_guard(recipe)
        if reason:
            raise UnsupportedPlan(reason)
        # Runtime helpers belong to this package.
        # Resolve runtime helpers through package imports.
        try:
            module = importlib.import_module('erstream.backends.dpa4c.runtime_ops.dpa4clr_graph_capacity_guard')
            if Path(module.__file__).resolve() != source_file(self.source_root, SOURCE):
                raise UnsupportedPlan('unexpected graph capacity guard module')
            with module.graph_capacity_guard() as guard:
                with super().activate(dict(recipe, execution_schedule=BASE_SCHEDULE)) as record:
                    record.update(recipe=dict(recipe), execution_schedule=SCHEDULE,
                                  graph_capacity_guard=guard)
                    yield record
        finally:
            pass  # Package imports leave interpreter search paths unchanged.


def capacity_guard_strategy(base_strategy):
    from .lr_strategy_catalog import NativeStrategy
    base = base_strategy.lowering
    if type(base) is not PeriodicPacketCudaInferenceLowering:
        raise ValueError('matching periodic packet candidate required')
    if base_strategy.recipe.get('execution_schedule') != BASE_SCHEDULE:
        raise ValueError('matching periodic packet schedule required')
    recipe = dict(base_strategy.recipe, execution_schedule=SCHEDULE,
                  edge_slot_limit_exclusive=2**31,
                  graph_capacity_source_sha256=sha(base.source_root / SOURCE))
    lowering = CapacityGuardCudaInferenceLowering(base.evaluator, source_root=base.source_root,
        candidate=base.candidate, readout_build=base.readout_build, environment=base.environment,config=getattr(base,'config',None),
        output=base.output.with_name(base.output.name + '-capacity-guard'))
    sources = dict(base_strategy.source_sha256)
    for name in (SOURCE, BACKEND):
        sources[name] = sha(base.source_root / name)
    return NativeStrategy(base_strategy.name + '-capacity-guard', lowering, recipe, sources)
