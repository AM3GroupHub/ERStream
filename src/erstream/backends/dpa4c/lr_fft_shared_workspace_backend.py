# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Experimental explicit cuFFT workspace sharing over the owned force flow."""
from contextlib import contextmanager
from copy import deepcopy
import importlib
from pathlib import Path

from .resources import source_file

from .lr_inference_executor import UnsupportedPlan
from .lr_pipeline_compiler import CompiledInferenceProgram
from .lr_pme_force_flow_backend import PmeForceFlowLowering,pme_force_flow_strategy
from .lr_strategy_catalog import NativeStrategy
from .lr_spatial_backend import sha

SOURCE='src/erstream/backends/dpa4c/runtime_ops/dpa4clr_fft_shared_workspace.py'
BACKEND='src/erstream/backends/dpa4c/lr_fft_shared_workspace_backend.py'
DEPENDENCIES=('src/erstream/backends/dpa4c/runtime_ops/dpa4clr_padded_fft.py','src/erstream/backends/dpa4c/runtime_ops/dpa4clr_inverse_arena.py')
SUFFIX='-shared-cufft-workspace-v1'


class SharedFftWorkspaceLowering:
    def __init__(self,base,schedule):self.base=base;self.base_schedule=schedule
    def __getattr__(self,name):return getattr(self.base,name)
    def _guard(self,recipe):
        if recipe.get('execution_schedule')!=self.base_schedule+SUFFIX:return 'shared FFT schedule mismatch'
        if recipe.get('fft_workspace_storage')!='owned-single-stream-shared-v1':return 'FFT workspace ownership mismatch'
        if recipe.get('fft_shared_workspace_source_sha256')!=sha(self.source_root/SOURCE):return 'FFT sharing source changed'
        if recipe.get('fft_shared_workspace_dependencies')!={p:sha(self.source_root/p) for p in DEPENDENCIES}:return 'FFT plan dependencies changed'
        return None
    def eligible(self,workload,recipe):
        return self._guard(recipe) or self.base.eligible(workload,dict(recipe,execution_schedule=self.base_schedule))
    @contextmanager
    def activate(self,recipe):
        reason=self._guard(recipe)
        if reason:raise UnsupportedPlan(reason)
        # Package imports do not modify interpreter search paths.
        try:
            helper=importlib.import_module('erstream.backends.dpa4c.runtime_ops.dpa4clr_fft_shared_workspace')
            if Path(helper.__file__).resolve()!=source_file(self.source_root, SOURCE):raise UnsupportedPlan('unexpected FFT workspace helper')
            with helper.shared_fft_workspace(self.output/'shared-fft-workspace') as ownership:
                with self.base.activate(dict(recipe,execution_schedule=self.base_schedule)) as record:
                    record.update(recipe=dict(recipe),execution_schedule=recipe['execution_schedule'],fft_shared_workspace=ownership)
                    yield record
        finally:pass  # Package imports leave interpreter search paths unchanged.


def shared_fft_strategy(seed):
    if type(seed.lowering) is not PmeForceFlowLowering:raise ValueError('owned complete PME force-flow plan required')
    recipe=dict(seed.recipe,execution_schedule=seed.lowering.base_schedule)
    for key in ('pme_force_flow_storage','pme_force_flow_source_sha256','pme_force_flow_dependency_sha256'):recipe.pop(key)
    clone=pme_force_flow_strategy(NativeStrategy(seed.name+'-clone',seed.lowering.base,recipe,dict(seed.source_sha256)))
    recipe=dict(clone.recipe,execution_schedule=clone.recipe['execution_schedule']+SUFFIX,
        fft_workspace_storage='owned-single-stream-shared-v1',fft_shared_workspace_source_sha256=sha(seed.lowering.source_root/SOURCE),
        fft_shared_workspace_dependencies={p:sha(seed.lowering.source_root/p) for p in DEPENDENCIES})
    sources=dict(clone.source_sha256)
    for p in (SOURCE,BACKEND,*DEPENDENCIES):sources[p]=sha(seed.lowering.source_root/p)
    return NativeStrategy(seed.name+'-shared-fft',SharedFftWorkspaceLowering(clone.lowering,clone.recipe['execution_schedule']),recipe,sources)


def compile_shared_fft_workspace(program,*,max_candidates,include_original=True):
    if type(program) is not CompiledInferenceProgram:raise ValueError('compiled inference program required')
    if type(max_candidates) is not int or max_candidates<1 or type(include_original) is not bool:raise ValueError('explicit FFT candidate budget required')
    seeds=[s for s in program.strategies if type(s.lowering) is PmeForceFlowLowering]
    if (len(program.strategies) if include_original else 0)+len(seeds)>max_candidates:raise ValueError('shared FFT candidate budget exceeded')
    strategies=tuple((list(program.strategies) if include_original else [])+[shared_fft_strategy(s) for s in seeds])
    manifest=deepcopy(program.manifest)
    manifest['fft_shared_workspace']=dict(max_candidates=max_candidates,include_original=include_original,
        scope='Private explicit shared workspace across sequential FP64 cuFFT plans on one stream; complete medium parity and capacity qualification required; unchanged descriptors, physics and FFT data buffers.')
    manifest['candidates']=[dict(name=s.name,implementation=deepcopy(s.recipe),source_sha256=dict(s.source_sha256)) for s in strategies]
    manifest['path']='candidates' if strategies else 'reference'
    return CompiledInferenceProgram(strategies,manifest,program.source_root)
