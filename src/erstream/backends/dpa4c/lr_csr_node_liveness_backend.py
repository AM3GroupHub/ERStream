# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Guarded dead node metadata over direct-CSR inference."""
from contextlib import contextmanager
import importlib
from pathlib import Path

from .resources import source_file
from .lr_inference_executor import UnsupportedPlan
from .lr_spatial_backend import sha
from .lr_direct_csr_backend import DirectCsrCudaInferenceLowering, SCHEDULE as BASE_SCHEDULE

SCHEDULE = 'streamed-heads-direct-csr-node-live-v1'
SOURCE = 'src/erstream/backends/dpa4c/runtime_ops/dpa4clr_csr_node_liveness.py'


class CsrNodeLivenessCudaInferenceLowering(DirectCsrCudaInferenceLowering):
    def eligible(self, workload, recipe):
        if recipe.get('execution_schedule') != SCHEDULE or recipe.get('canonical_node_metadata') != 'elided':
            return 'canonical node metadata mismatch'
        if recipe.get('csr_node_liveness_source_sha256') != sha(self.source_root / SOURCE):
            return 'canonical node liveness source changed'
        return super().eligible(workload, dict(recipe, execution_schedule=BASE_SCHEDULE))

    @contextmanager
    def activate(self, recipe):
        if (recipe.get('execution_schedule') != SCHEDULE or recipe.get('canonical_node_metadata') != 'elided'
                or recipe.get('csr_node_liveness_source_sha256') != sha(self.source_root / SOURCE)):
            raise UnsupportedPlan('unqualified canonical node liveness/source')
        # Package imports do not modify interpreter search paths.
        try:
            module = importlib.import_module('erstream.backends.dpa4c.runtime_ops.dpa4clr_csr_node_liveness')
            if Path(module.__file__).resolve() != source_file(self.source_root, SOURCE):
                raise UnsupportedPlan('unexpected canonical node liveness module')
            with module.dead_node_metadata() as ownership:
                with super().activate(dict(recipe, execution_schedule=BASE_SCHEDULE)) as record:
                    record.update(recipe=dict(recipe), execution_schedule=SCHEDULE, csr_node_liveness=ownership)
                    yield record
        finally:
            pass  # Package imports leave interpreter search paths unchanged.


def csr_node_liveness_strategy(base_strategy):
    from .lr_strategy_catalog import NativeStrategy
    base = base_strategy.lowering
    if not isinstance(base, DirectCsrCudaInferenceLowering) or base_strategy.recipe.get('execution_schedule') != BASE_SCHEDULE:
        raise ValueError('qualified direct CSR base required')
    recipe = dict(base_strategy.recipe, execution_schedule=SCHEDULE, canonical_node_metadata='elided',
                  csr_node_liveness_source_sha256=sha(base.source_root / SOURCE))
    lowering = CsrNodeLivenessCudaInferenceLowering(base.evaluator, source_root=base.source_root,
        candidate=base.candidate, readout_build=base.readout_build, environment=base.environment,config=getattr(base,'config',None),
        output=base.output.with_name(base.output.name + '-node-live'))
    sources = dict(base_strategy.source_sha256)
    for name in (SOURCE, 'src/erstream/backends/dpa4c/lr_csr_node_liveness_backend.py'):
        sources[name] = sha(base.source_root / name)
    return NativeStrategy(base_strategy.name + '-node-live', lowering, recipe, sources)
