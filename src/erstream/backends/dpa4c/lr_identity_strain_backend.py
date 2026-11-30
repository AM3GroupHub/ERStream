# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Opt-in fresh-zero-strain coordinate views over the guarded force-buffer plan.

The reused source lowering preserves the full first strain VJP. It is not a
finite-strain matrix multiply substitution or a training/second-derivative ABI.
"""
from contextlib import contextmanager
from copy import deepcopy
import importlib
from pathlib import Path

from .resources import source_file

from .lr_inference_executor import UnsupportedPlan
from .lr_pme_force_buffer_backend import PmeForceBufferLowering
from .lr_spatial_backend import sha

SOURCE='src/erstream/backends/dpa4c/runtime_ops/dpa4clr_identity_strain.py'
BACKEND='src/erstream/backends/dpa4c/lr_identity_strain_backend.py'
SUFFIX='-identity-strain-v1'


class IdentityStrainCudaLowering:
    def __init__(self,base,base_schedule):
        self.base=base;self.base_schedule=base_schedule

    def __getattr__(self,name):return getattr(self.base,name)

    def _guard(self,recipe):
        if recipe.get('execution_schedule')!=self.base_schedule+SUFFIX:
            return 'identity-strain schedule mismatch'
        if recipe.get('zero_strain_coordinates')!='readonly-view-full-first-vjp-v1':
            return 'identity-strain first-derivative contract mismatch'
        if recipe.get('identity_strain_source_sha256')!=sha(self.source_root/SOURCE):
            return 'identity-strain source changed'
        if not recipe.get('single_stream') or recipe.get('final_accumulation')!='float64':
            return 'identity-strain requires the single-stream FP64 contract'
        return None

    def eligible(self,workload,recipe):
        reason=self._guard(recipe)
        if reason:return reason
        if 'stress' not in workload.outputs:return 'identity-strain specialization requires virial'
        return self.base.eligible(workload,dict(recipe,execution_schedule=self.base_schedule))

    @contextmanager
    def activate(self,recipe):
        reason=self._guard(recipe)
        if reason:raise UnsupportedPlan(reason)
        # Package imports do not modify interpreter search paths.
        try:
            module=importlib.import_module('erstream.backends.dpa4c.runtime_ops.dpa4clr_identity_strain')
            if Path(module.__file__).resolve()!=source_file(self.source_root, SOURCE):
                raise UnsupportedPlan('unexpected identity-strain module')
            with module.identity_strain_coordinates() as ownership:
                with self.base.activate(dict(recipe,execution_schedule=self.base_schedule)) as record:
                    record.update(recipe=dict(recipe),execution_schedule=recipe['execution_schedule'],identity_strain=ownership)
                    yield record
        finally:pass  # Package imports leave interpreter search paths unchanged.


def identity_strain_strategy(seed):
    from .lr_strategy_catalog import NativeStrategy
    base=seed.lowering
    if type(base) is not PmeForceBufferLowering:
        raise ValueError('qualified caller-force-buffer lowering required')
    underlying=base.base
    clone=type(underlying)(underlying.evaluator,source_root=underlying.source_root,candidate=underlying.candidate,
        readout_build=underlying.readout_build,environment=underlying.environment,config=underlying.config,
        output=underlying.output.with_name(underlying.output.name+'-identity-strain'))
    parent=PmeForceBufferLowering(clone,base.base_schedule)
    schedule=seed.recipe['execution_schedule']
    recipe=dict(seed.recipe,execution_schedule=schedule+SUFFIX,
        zero_strain_coordinates='readonly-view-full-first-vjp-v1',identity_strain_source_sha256=sha(base.source_root/SOURCE))
    sources=dict(seed.source_sha256)
    for name in (SOURCE,BACKEND):sources[name]=sha(base.source_root/name)
    return NativeStrategy(seed.name+'-identity-strain',IdentityStrainCudaLowering(parent,schedule),recipe,sources)


def compile_identity_strain(program,*,max_candidates,include_original=True):
    from .lr_pipeline_compiler import CompiledInferenceProgram
    if type(program) is not CompiledInferenceProgram:raise ValueError('compiled inference program required')
    if type(max_candidates) is not int or max_candidates<1 or type(include_original) is not bool:
        raise ValueError('explicit positive identity-strain budget and boolean retention policy required')
    seeds=[s for s in program.strategies if type(s.lowering) is PmeForceBufferLowering]
    count=(len(program.strategies) if include_original else 0)+len(seeds)
    if count>max_candidates:raise ValueError('identity-strain compiler candidate budget exceeded')
    strategies=list(program.strategies) if include_original else []
    strategies.extend(identity_strain_strategy(s) for s in seeds)
    manifest=deepcopy(program.manifest)
    manifest['identity_strain']=dict(max_candidates=max_candidates,include_original=include_original,
        ownership='readonly caller coordinates through the complete first PME/strain backward',
        derivative='full first transform VJP; fresh zero symmetric strain only',
        scope='Opt-in compiler view specialization; numerical, cost and capacity admission are separate.')
    manifest['candidates']=[dict(name=s.name,implementation=deepcopy(s.recipe),source_sha256=deepcopy(s.source_sha256)) for s in strategies]
    manifest['path']='candidates' if strategies else 'reference'
    return CompiledInferenceProgram(tuple(strategies),manifest,program.source_root)
