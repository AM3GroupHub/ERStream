# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Owned inverse FFT and pitched-grid gather over the fixed full-BEC plan."""
from contextlib import contextmanager
import importlib
import inspect
from pathlib import Path

from .resources import source_file
from .lr_fitting_liveness_backend import FittingLivenessCudaInferenceLowering,SCHEDULE as BASE_SCHEDULE
from .lr_padded_fft_backend import cached_sha
from .lr_spatial_backend import sha
from .lr_inference_executor import UnsupportedPlan
SCHEDULE='streamed-heads-inverse-arena-v1'
SOURCE='src/erstream/backends/dpa4c/runtime_ops/dpa4clr_inverse_arena.py'


def dependency_sources():
    import warp
    from nvalchemiops.torch import spline
    from nvalchemiops.math import spline as kernels
    return {str(p):cached_sha(p) for p in [Path(spline.__file__),Path(kernels.__file__),Path(inspect.getsourcefile(warp.from_torch))]}


class InverseArenaCudaInferenceLowering(FittingLivenessCudaInferenceLowering):
    def _arena_guard(self,recipe):
        return (recipe.get('execution_schedule')==SCHEDULE and recipe.get('inverse_fft_storage')=='consume-spectrum-pitched-gather-v1'
            and recipe.get('inverse_arena_source_sha256')==sha(self.source_root/SOURCE)
            and recipe.get('inverse_arena_dependency_sha256')==dependency_sources())
    def eligible(self,workload,recipe):
        if not self._arena_guard(recipe):return 'inverse arena ownership/source mismatch'
        return super().eligible(workload,dict(recipe,execution_schedule=BASE_SCHEDULE))
    @contextmanager
    def activate(self,recipe):
        if not self._arena_guard(recipe):raise UnsupportedPlan('unqualified inverse arena ownership/source')
        # Package imports do not modify interpreter search paths.
        try:
            module=importlib.import_module('erstream.backends.dpa4c.runtime_ops.dpa4clr_inverse_arena')
            if Path(module.__file__).resolve()!=source_file(self.source_root, SOURCE):raise UnsupportedPlan('unexpected inverse arena module')
            with module.inverse_pme_arena() as ownership:
                with super().activate(dict(recipe,execution_schedule=BASE_SCHEDULE)) as record:
                    record.update(recipe=dict(recipe),execution_schedule=SCHEDULE,inverse_arena=ownership)
                    yield record
        finally:pass  # Package imports leave interpreter search paths unchanged.


def inverse_arena_strategy(base_strategy):
    from .lr_strategy_catalog import NativeStrategy
    base=base_strategy.lowering
    if type(base) is not FittingLivenessCudaInferenceLowering or base_strategy.recipe.get('execution_schedule')!=BASE_SCHEDULE:
        raise ValueError('matching owned spectrum and fitting liveness required')
    recipe=dict(base_strategy.recipe,execution_schedule=SCHEDULE,inverse_fft_storage='consume-spectrum-pitched-gather-v1',
        inverse_arena_source_sha256=sha(base.source_root/SOURCE),inverse_arena_dependency_sha256=dependency_sources())
    lowering=InverseArenaCudaInferenceLowering(base.evaluator,source_root=base.source_root,candidate=base.candidate,
        readout_build=base.readout_build,environment=base.environment,config=getattr(base,'config',None),output=base.output.with_name(base.output.name+'-inverse-arena'))
    sources=dict(base_strategy.source_sha256)
    for name in (SOURCE,'src/erstream/backends/dpa4c/lr_inverse_arena_backend.py'):sources[name]=sha(base.source_root/name)
    return NativeStrategy(base_strategy.name+'-inverse-arena',lowering,recipe,sources)
