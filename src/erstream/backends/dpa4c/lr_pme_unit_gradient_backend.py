# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Opt-in readonly unit-cotangent aliasing over the composed lifetime pipeline."""
from contextlib import contextmanager
from copy import deepcopy
import importlib
import importlib.util
from pathlib import Path

from .resources import source_file

from .lr_identity_strain_backend import IdentityStrainCudaLowering
from .lr_pme_force_buffer_backend import PmeForceBufferLowering
from .lr_inference_executor import UnsupportedPlan
from .lr_spatial_backend import sha

SOURCE='src/erstream/backends/dpa4c/runtime_ops/dpa4clr_pme_unit_gradient.py'
BACKEND='src/erstream/backends/dpa4c/lr_pme_unit_gradient_backend.py'
SUFFIX='-pme-unit-gradient-v1'


def dependency():
    path=Path(importlib.util.find_spec('nvalchemiops.torch.interactions.electrostatics.pme').origin)
    return {str(path):sha(path)}


class UnitPmeGradientLowering:
    def __init__(self,base,base_schedule):self.base=base;self.base_schedule=base_schedule

    def __getattr__(self,name):return getattr(self.base,name)

    def _guard(self,recipe):
        if recipe.get('execution_schedule')!=self.base_schedule+SUFFIX:return 'unit-gradient schedule mismatch'
        if recipe.get('pme_cotangent')!='source-proved-unit-first-gradient-alias-v1':return 'unit-gradient contract mismatch'
        if recipe.get('pme_unit_gradient_source_sha256')!=sha(self.source_root/SOURCE):return 'unit-gradient source changed'
        if recipe.get('pme_unit_gradient_dependency_sha256')!=dependency():return 'cached PME backward source changed'
        if not recipe.get('single_stream') or recipe.get('final_accumulation')!='float64':return 'single-stream FP64 inference required'
        return None

    def eligible(self,workload,recipe):
        reason=self._guard(recipe)
        return reason or self.base.eligible(workload,dict(recipe,execution_schedule=self.base_schedule))

    @contextmanager
    def activate(self,recipe):
        reason=self._guard(recipe)
        if reason:raise UnsupportedPlan(reason)
        # Package imports do not modify interpreter search paths.
        try:
            module=importlib.import_module('erstream.backends.dpa4c.runtime_ops.dpa4clr_pme_unit_gradient')
            if Path(module.__file__).resolve()!=source_file(self.source_root, SOURCE):raise UnsupportedPlan('unexpected unit-gradient module')
            with self.base.activate(dict(recipe,execution_schedule=self.base_schedule)) as record:
                directory=self.output/('pme-unit-gradient-'+str(len(self.activations)))
                with module.readonly_unit_pme_gradients(directory) as ownership:
                    record.update(recipe=dict(recipe),execution_schedule=recipe['execution_schedule'],pme_unit_gradient=ownership)
                    yield record
        finally:pass  # Package imports leave interpreter search paths unchanged.


def unit_pme_gradient_strategy(seed):
    from .lr_strategy_catalog import NativeStrategy
    base=seed.lowering
    if type(base) is not IdentityStrainCudaLowering or type(base.base) is not PmeForceBufferLowering:
        raise ValueError('qualified composed strain/force-buffer lowering required')
    underlying=base.base.base
    clone=type(underlying)(underlying.evaluator,source_root=underlying.source_root,candidate=underlying.candidate,
        readout_build=underlying.readout_build,environment=underlying.environment,config=underlying.config,
        output=underlying.output.with_name(underlying.output.name+'-pme-unit-gradient'))
    borrow=PmeForceBufferLowering(clone,base.base.base_schedule)
    identity=IdentityStrainCudaLowering(borrow,base.base_schedule)
    schedule=seed.recipe['execution_schedule']
    recipe=dict(seed.recipe,execution_schedule=schedule+SUFFIX,
        pme_cotangent='source-proved-unit-first-gradient-alias-v1',
        pme_unit_gradient_source_sha256=sha(base.source_root/SOURCE),pme_unit_gradient_dependency_sha256=dependency())
    sources=dict(seed.source_sha256)
    for name in (SOURCE,BACKEND):sources[name]=sha(base.source_root/name)
    return NativeStrategy(seed.name+'-pme-unit-gradient',UnitPmeGradientLowering(identity,schedule),recipe,sources)


def compile_unit_pme_gradients(program,*,max_candidates,include_original=True):
    from .lr_pipeline_compiler import CompiledInferenceProgram
    if type(program) is not CompiledInferenceProgram:raise ValueError('compiled inference program required')
    if type(max_candidates) is not int or max_candidates<1 or type(include_original) is not bool:
        raise ValueError('explicit positive unit-gradient budget and boolean retention policy required')
    seeds=[s for s in program.strategies if type(s.lowering) is IdentityStrainCudaLowering]
    count=(len(program.strategies) if include_original else 0)+len(seeds)
    if count>max_candidates:raise ValueError('unit-gradient compiler candidate budget exceeded')
    strategies=list(program.strategies) if include_original else []
    strategies.extend(unit_pme_gradient_strategy(s) for s in seeds)
    manifest=deepcopy(program.manifest)
    manifest['pme_unit_gradient']=dict(max_candidates=max_candidates,include_original=include_original,
        ownership='readonly detached cached first derivatives, no in-place modification',
        scope='Source-proved global unit energy seed only. Higher-order/nonuniform/unowned calls preserve original backward. Opt-in; fidelity, cost and capacity admission remain separate.')
    manifest['candidates']=[dict(name=s.name,implementation=deepcopy(s.recipe),source_sha256=deepcopy(s.source_sha256)) for s in strategies]
    manifest['path']='candidates' if strategies else 'reference'
    return CompiledInferenceProgram(tuple(strategies),manifest,program.source_root)
