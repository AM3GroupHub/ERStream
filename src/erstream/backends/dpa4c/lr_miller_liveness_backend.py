# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Guarded Miller-grid cache retirement over unchanged reciprocal tensor ABI."""
from contextlib import contextmanager
import importlib
import inspect
from pathlib import Path

from .resources import source_file, producer_source_identity
from .lr_fitting_liveness_backend import FittingLivenessCudaInferenceLowering,SCHEDULE as BASE_SCHEDULE
from .lr_padded_fft_backend import cached_sha
from .lr_spatial_backend import sha
from .lr_inference_executor import UnsupportedPlan
SCHEDULE='streamed-heads-miller-retirement-v1'
SOURCE='src/erstream/backends/dpa4c/runtime_ops/dpa4clr_miller_liveness.py'


class MillerLivenessCudaInferenceLowering(FittingLivenessCudaInferenceLowering):
    def _miller_guard(self,recipe):
        term=self.evaluator.long_range_energy
        return (recipe.get('execution_schedule')==SCHEDULE and recipe.get('miller_grid_storage')=='retire-after-native-reciprocal-v1'
            and recipe.get('miller_liveness_source_sha256')==sha(self.source_root/SOURCE)
            and recipe.get('miller_producer_sha256')==cached_sha(Path(inspect.getsourcefile(type(term)))) and term.method=='pme')
    def eligible(self,workload,recipe):
        if not self._miller_guard(recipe):return 'Miller ownership/source mismatch'
        return super().eligible(workload,dict(recipe,execution_schedule=BASE_SCHEDULE))
    @contextmanager
    def activate(self,recipe):
        if not self._miller_guard(recipe):raise UnsupportedPlan('unqualified Miller cache retirement')
        # Package imports do not modify interpreter search paths.
        try:
            module=importlib.import_module('erstream.backends.dpa4c.runtime_ops.dpa4clr_miller_liveness')
            if Path(module.__file__).resolve()!=source_file(self.source_root, SOURCE):raise UnsupportedPlan('unexpected Miller retirement module')
            with module.retired_miller_cache(self.evaluator.long_range_energy) as ownership:
                with super().activate(dict(recipe,execution_schedule=BASE_SCHEDULE)) as record:
                    record.update(recipe=dict(recipe),execution_schedule=SCHEDULE,miller_retirement=ownership)
                    yield record
        finally:pass  # Package imports leave interpreter search paths unchanged.


def miller_liveness_strategy(base_strategy):
    from .lr_strategy_catalog import NativeStrategy
    base=base_strategy.lowering
    if type(base) is not FittingLivenessCudaInferenceLowering or base_strategy.recipe.get('execution_schedule')!=BASE_SCHEDULE:
        raise ValueError('matching fixed inference resource plan required')
    term=base.evaluator.long_range_energy;path=Path(inspect.getsourcefile(type(term)))
    recipe=dict(base_strategy.recipe,execution_schedule=SCHEDULE,miller_grid_storage='retire-after-native-reciprocal-v1',miller_liveness_source_sha256=sha(base.source_root/SOURCE),miller_producer_sha256=cached_sha(path))
    lowering=MillerLivenessCudaInferenceLowering(base.evaluator,source_root=base.source_root,candidate=base.candidate,
        readout_build=base.readout_build,environment=base.environment,config=getattr(base,'config',None),output=base.output.with_name(base.output.name+'-miller-live'))
    sources=dict(base_strategy.source_sha256)
    for name in (SOURCE,'src/erstream/backends/dpa4c/lr_miller_liveness_backend.py'):sources[name]=sha(base.source_root/name)
    name,digest=producer_source_identity(base.source_root,path,'deepmd_lr/lr/term.py')
    sources[name]=digest
    return NativeStrategy(base_strategy.name+'-miller-live',lowering,recipe,sources)
