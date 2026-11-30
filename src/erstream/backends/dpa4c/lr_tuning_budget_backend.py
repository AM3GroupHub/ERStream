# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Resource-budgeted optional Inductor tuning over the node-live CSR pipeline."""
from contextlib import contextmanager
import importlib
from pathlib import Path

from .resources import source_file
from .lr_inference_executor import UnsupportedPlan
from .lr_spatial_backend import sha
from .lr_csr_node_liveness_backend import CsrNodeLivenessCudaInferenceLowering, SCHEDULE as BASE_SCHEDULE

SCHEDULE = 'streamed-heads-direct-csr-budgeted-tuning-v1'
SOURCE = 'src/erstream/backends/dpa4c/runtime_ops/dpa4clr_tuning_budget.py'


def runtime_sources():
    from torch._inductor.runtime import benchmarking, triton_heuristics
    return {'inductor_benchmarking': sha(benchmarking.__file__),
            'inductor_triton_heuristics': sha(triton_heuristics.__file__)}


class BudgetedTuningCudaInferenceLowering(CsrNodeLivenessCudaInferenceLowering):
    def eligible(self, workload, recipe):
        if recipe.get('execution_schedule') != SCHEDULE or recipe.get('optional_tuning_reserve_bytes') != 134217728:
            return 'tuning memory policy mismatch'
        if recipe.get('tuning_budget_source_sha256') != sha(self.source_root / SOURCE):
            return 'tuning policy source changed'
        if recipe.get('tuning_runtime_sha256') != runtime_sources():
            return 'tuning runtime source changed'
        return super().eligible(workload, dict(recipe, execution_schedule=BASE_SCHEDULE))

    @contextmanager
    def activate(self, recipe):
        if (recipe.get('execution_schedule') != SCHEDULE or recipe.get('optional_tuning_reserve_bytes') != 134217728
                or recipe.get('tuning_budget_source_sha256') != sha(self.source_root / SOURCE)
                or recipe.get('tuning_runtime_sha256') != runtime_sources()):
            raise UnsupportedPlan('unqualified tuning policy/source')
        # Package imports do not modify interpreter search paths.
        try:
            module = importlib.import_module('erstream.backends.dpa4c.runtime_ops.dpa4clr_tuning_budget')
            if Path(module.__file__).resolve() != source_file(self.source_root, SOURCE):
                raise UnsupportedPlan('unexpected tuning policy module')
            with module.bounded_coordinate_tuning(recipe['optional_tuning_reserve_bytes']) as ownership:
                with super().activate(dict(recipe, execution_schedule=BASE_SCHEDULE)) as record:
                    record.update(recipe=dict(recipe), execution_schedule=SCHEDULE, tuning_budget=ownership)
                    yield record
        finally:
            pass  # Package imports leave interpreter search paths unchanged.


def budgeted_tuning_strategy(base_strategy):
    from .lr_strategy_catalog import NativeStrategy
    base = base_strategy.lowering
    if not isinstance(base, CsrNodeLivenessCudaInferenceLowering) or base_strategy.recipe.get('execution_schedule') != BASE_SCHEDULE:
        raise ValueError('qualified node-live CSR base required')
    recipe = dict(base_strategy.recipe, execution_schedule=SCHEDULE, optional_tuning_reserve_bytes=134217728,
                  tuning_budget_source_sha256=sha(base.source_root / SOURCE), tuning_runtime_sha256=runtime_sources())
    lowering = BudgetedTuningCudaInferenceLowering(base.evaluator, source_root=base.source_root,
        candidate=base.candidate, readout_build=base.readout_build, environment=base.environment,config=getattr(base,'config',None),
        output=base.output.with_name(base.output.name + '-tuning-budget'))
    sources = dict(base_strategy.source_sha256)
    for name in (SOURCE, 'src/erstream/backends/dpa4c/lr_tuning_budget_backend.py'):
        sources[name] = sha(base.source_root / name)
    return NativeStrategy(base_strategy.name + '-tuning-budget', lowering, recipe, sources)
