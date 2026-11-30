# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Guarded convolution/virial fusion over the owned FP64 FFT pipeline."""
from contextlib import contextmanager
import importlib
from pathlib import Path

from .resources import source_file
from .lr_padded_fft_backend import PaddedFftCudaInferenceLowering,SCHEDULE as BASE_SCHEDULE,cached_sha
from .lr_spatial_backend import sha
from .lr_inference_executor import UnsupportedPlan

SCHEDULE='streamed-heads-fused-spectrum-v1'
SOURCE='src/erstream/backends/dpa4c/runtime_ops/dpa4clr_fused_spectrum.py'


def dependency_sources():
    from nvalchemiops.torch.interactions.electrostatics import pme
    from nvalchemiops.interactions.electrostatics import pme_factory,pme_kernels,_factory_common
    return {str(Path(m.__file__)):cached_sha(Path(m.__file__)) for m in (pme,pme_factory,pme_kernels,_factory_common)}


class FusedSpectrumCudaInferenceLowering(PaddedFftCudaInferenceLowering):
    def _fusion_guard(self,recipe):
        return (recipe.get('execution_schedule')==SCHEDULE and recipe.get('convolution_storage')=='consume-after-register-virial-v1'
            and recipe.get('fused_spectrum_source_sha256')==sha(self.source_root/SOURCE)
            and recipe.get('fused_spectrum_dependency_sha256')==dependency_sources())
    def eligible(self,workload,recipe):
        if not self._fusion_guard(recipe):return 'fused spectrum ownership/source mismatch'
        return super().eligible(workload,dict(recipe,execution_schedule=BASE_SCHEDULE))
    @contextmanager
    def activate(self,recipe):
        if not self._fusion_guard(recipe):raise UnsupportedPlan('unqualified fused spectrum ownership/source')
        # Package imports do not modify interpreter search paths.
        try:
            module=importlib.import_module('erstream.backends.dpa4c.runtime_ops.dpa4clr_fused_spectrum')
            if Path(module.__file__).resolve()!=source_file(self.source_root, SOURCE):raise UnsupportedPlan('unexpected fused spectrum module')
            with module.fused_pme_spectrum() as ownership:
                with super().activate(dict(recipe,execution_schedule=BASE_SCHEDULE)) as record:
                    record.update(recipe=dict(recipe),execution_schedule=SCHEDULE,fused_spectrum=ownership)
                    yield record
        finally:pass  # Package imports leave interpreter search paths unchanged.


def fused_spectrum_strategy(base_strategy):
    from .lr_strategy_catalog import NativeStrategy
    base=base_strategy.lowering
    if type(base) is not PaddedFftCudaInferenceLowering or base_strategy.recipe.get('execution_schedule')!=BASE_SCHEDULE:
        raise ValueError('owned FP64 FFT base required')
    recipe=dict(base_strategy.recipe,execution_schedule=SCHEDULE,convolution_storage='consume-after-register-virial-v1',
        fused_spectrum_source_sha256=sha(base.source_root/SOURCE),fused_spectrum_dependency_sha256=dependency_sources())
    lowering=FusedSpectrumCudaInferenceLowering(base.evaluator,source_root=base.source_root,candidate=base.candidate,
        readout_build=base.readout_build,environment=base.environment,config=getattr(base,'config',None),output=base.output.with_name(base.output.name+'-fused-spectrum'))
    sources=dict(base_strategy.source_sha256)
    for name in (SOURCE,'src/erstream/backends/dpa4c/lr_fused_spectrum_backend.py','src/erstream/backends/dpa4c/runtime_ops/sto_spectral_virial.py'):
        sources[name]=sha(base.source_root/name)
    return NativeStrategy(base_strategy.name+'-fused-spectrum',lowering,recipe,sources)
