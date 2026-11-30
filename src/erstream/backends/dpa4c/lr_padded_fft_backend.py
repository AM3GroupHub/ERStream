# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Explicit compiler-owned FP64 forward FFT storage over composite resources."""
from contextlib import contextmanager
import importlib
from pathlib import Path

from .resources import source_file
from .lr_composite_backend import CompositeCudaInferenceLowering,SCHEDULE as BASE_SCHEDULE
from .lr_inference_executor import UnsupportedPlan
from .lr_spatial_backend import sha
from .lr_cufft_runtime import cufft_library

SCHEDULE='streamed-heads-padded-forward-fft-v1'
SOURCE='src/erstream/backends/dpa4c/runtime_ops/dpa4clr_padded_fft.py'
RUNTIME_SOURCE='src/erstream/backends/dpa4c/lr_cufft_runtime.py'
_DEPENDENCY_CACHE={}


def cached_sha(path):
    path=Path(path)
    def stamp():
        s=path.stat();return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
    before=stamp();cached=_DEPENDENCY_CACHE.get(str(path))
    if cached is not None and cached[0]==before:return cached[1]
    digest=sha(path)
    if stamp()!=before:raise RuntimeError('FFT dependency changed while hashing')
    _DEPENDENCY_CACHE[str(path)]=(before,digest)
    return digest


def dependency_sources():
    import torch
    from nvalchemiops.torch import spline
    from nvalchemiops.math import spline as kernels
    library=cufft_library(torch)
    return {str(p):cached_sha(p) for p in (Path(spline.__file__),Path(kernels.__file__),library)}


class PaddedFftCudaInferenceLowering(CompositeCudaInferenceLowering):
    def _guard(self,recipe):
        return (recipe.get('execution_schedule')==SCHEDULE and recipe.get('forward_fft_storage')=='padded-spread-last-use-v1'
            and recipe.get('padded_fft_source_sha256')==sha(self.source_root/SOURCE)
            and recipe.get('padded_fft_runtime_source_sha256')==sha(self.source_root/RUNTIME_SOURCE)
            and recipe.get('padded_fft_dependency_sha256')==dependency_sources())
    def eligible(self,workload,recipe):
        if not self._guard(recipe):return 'padded FFT ownership/source mismatch'
        return super().eligible(workload,dict(recipe,execution_schedule=BASE_SCHEDULE))
    @contextmanager
    def activate(self,recipe):
        if not self._guard(recipe):raise UnsupportedPlan('unqualified padded FFT ownership/source')
        # Package imports do not modify interpreter search paths.
        try:
            module=importlib.import_module('erstream.backends.dpa4c.runtime_ops.dpa4clr_padded_fft')
            if Path(module.__file__).resolve()!=source_file(self.source_root, SOURCE):raise UnsupportedPlan('unexpected padded FFT module')
            with module.padded_pme_forward(recipe['fft_plane_tile']) as ownership:
                with super().activate(dict(recipe,execution_schedule=BASE_SCHEDULE)) as record:
                    record.update(recipe=dict(recipe),execution_schedule=SCHEDULE,padded_fft=ownership)
                    yield record
        finally:pass  # Package imports leave interpreter search paths unchanged.


def padded_fft_strategy(base_strategy):
    from .lr_strategy_catalog import NativeStrategy
    base=base_strategy.lowering
    if type(base) is not CompositeCudaInferenceLowering or base_strategy.recipe.get('execution_schedule')!=BASE_SCHEDULE:
        raise ValueError('composite whole-pipeline base required')
    recipe=dict(base_strategy.recipe,execution_schedule=SCHEDULE,forward_fft_storage='padded-spread-last-use-v1',
        padded_fft_source_sha256=sha(base.source_root/SOURCE),
        padded_fft_runtime_source_sha256=sha(base.source_root/RUNTIME_SOURCE),padded_fft_dependency_sha256=dependency_sources())
    lowering=PaddedFftCudaInferenceLowering(base.evaluator,source_root=base.source_root,candidate=base.candidate,
        readout_build=base.readout_build,environment=base.environment,config=getattr(base,'config',None),output=base.output.with_name(base.output.name+'-padded-fft'))
    sources=dict(base_strategy.source_sha256)
    for name in (SOURCE,RUNTIME_SOURCE,'src/erstream/backends/dpa4c/lr_padded_fft_backend.py'):sources[name]=sha(base.source_root/name)
    return NativeStrategy(base_strategy.name+'-padded-fft',lowering,recipe,sources)
