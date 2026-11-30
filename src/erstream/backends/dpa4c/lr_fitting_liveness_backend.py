# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Composed PME fusion and fitting workspace lifetime refinement."""
from contextlib import contextmanager
import importlib
from pathlib import Path

from .resources import source_file
from .lr_fused_spectrum_backend import FusedSpectrumCudaInferenceLowering,SCHEDULE as BASE_SCHEDULE
from .lr_spatial_backend import sha
from .lr_inference_executor import UnsupportedPlan
SCHEDULE='streamed-heads-fused-spectrum-fitting-live-v1'
SOURCE='src/erstream/backends/dpa4c/runtime_ops/dpa4clr_fitting_liveness.py'


class FittingLivenessCudaInferenceLowering(FusedSpectrumCudaInferenceLowering):
    def _liveness_guard(self,recipe):
        return (recipe.get('execution_schedule')==SCHEDULE and recipe.get('fitting_workspace_liveness')=='release-output-pop-pre-v1'
            and recipe.get('resource_passes',{}).get('fitting_subtile_nodes')==16384
            and recipe.get('fitting_liveness_source_sha256')==sha(self.source_root/SOURCE))
    def eligible(self,workload,recipe):
        if not self._liveness_guard(recipe):return 'fitting workspace lifetime/source mismatch'
        return super().eligible(workload,dict(recipe,execution_schedule=BASE_SCHEDULE))
    @contextmanager
    def activate(self,recipe):
        if not self._liveness_guard(recipe):raise UnsupportedPlan('unqualified fitting workspace lifetime/source')
        # Package imports do not modify interpreter search paths.
        try:
            module=importlib.import_module('erstream.backends.dpa4c.runtime_ops.dpa4clr_fitting_liveness')
            if Path(module.__file__).resolve()!=source_file(self.source_root, SOURCE):raise UnsupportedPlan('unexpected fitting liveness module')
            with module.fitting_workspace_liveness() as ownership:
                with super().activate(dict(recipe,execution_schedule=BASE_SCHEDULE)) as record:
                    record.update(recipe=dict(recipe),execution_schedule=SCHEDULE,fitting_liveness=ownership)
                    yield record
        finally:pass  # Package imports leave interpreter search paths unchanged.


def fitting_liveness_strategy(base_strategy):
    from .lr_strategy_catalog import NativeStrategy
    base=base_strategy.lowering
    if type(base) is not FusedSpectrumCudaInferenceLowering or base_strategy.recipe.get('execution_schedule')!=BASE_SCHEDULE or base_strategy.recipe.get('resource_passes',{}).get('fitting_subtile_nodes')!=16384:
        raise ValueError('fused spectrum with fitting subtiles required')
    recipe=dict(base_strategy.recipe,execution_schedule=SCHEDULE,fitting_workspace_liveness='release-output-pop-pre-v1',fitting_liveness_source_sha256=sha(base.source_root/SOURCE))
    lowering=FittingLivenessCudaInferenceLowering(base.evaluator,source_root=base.source_root,candidate=base.candidate,
        readout_build=base.readout_build,environment=base.environment,config=getattr(base,'config',None),output=base.output.with_name(base.output.name+'-fitting-live'))
    sources=dict(base_strategy.source_sha256)
    for name in (SOURCE,'src/erstream/backends/dpa4c/lr_fitting_liveness_backend.py'):sources[name]=sha(base.source_root/name)
    return NativeStrategy(base_strategy.name+'-fitting-live',lowering,recipe,sources)
