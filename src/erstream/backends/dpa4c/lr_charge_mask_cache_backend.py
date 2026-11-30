# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Opt-in immutable charge-mask lifetime plan over readonly PME gradients."""
from contextlib import contextmanager
from copy import deepcopy
import importlib
import importlib.util
from pathlib import Path

from .resources import source_file

from .lr_identity_strain_backend import IdentityStrainCudaLowering
from .lr_pme_force_buffer_backend import PmeForceBufferLowering
from .lr_pme_unit_gradient_backend import UnitPmeGradientLowering
from .lr_inference_executor import UnsupportedPlan
from .lr_spatial_backend import sha

SOURCE='src/erstream/backends/dpa4c/runtime_ops/dpa4clr_charge_mask_cache.py'
BACKEND='src/erstream/backends/dpa4c/lr_charge_mask_cache_backend.py'
SUFFIX='-owned-charge-mask-v1'


def dependency():
    names=('deepmd_lr.fitting.charge','deepmd.pt.model.atomic_model.base_atomic_model',
        'deepmd_lr.nvalchemi.evaluator','deepmd_lr.nvalchemi.driver')
    return {str(Path(importlib.util.find_spec(n).origin)):sha(Path(importlib.util.find_spec(n).origin)) for n in names}


class ChargeMaskCacheLowering:
    def __init__(self,base,base_schedule):self.base=base;self.base_schedule=base_schedule

    def __getattr__(self,name):return getattr(self.base,name)

    def _guard(self,recipe):
        if recipe.get('execution_schedule')!=self.base_schedule+SUFFIX:return 'charge-mask schedule mismatch'
        if recipe.get('charge_mask_storage')!='owned-immutable-bool-retire-global-int64-v1':return 'charge-mask contract mismatch'
        if recipe.get('charge_mask_cache_source_sha256')!=sha(self.source_root/SOURCE):return 'charge-mask source changed'
        if recipe.get('charge_mask_cache_dependency_sha256')!=dependency():return 'charge-mask dependencies changed'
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
        lease=None
        try:
            module=importlib.import_module('erstream.backends.dpa4c.runtime_ops.dpa4clr_charge_mask_cache')
            unit=importlib.import_module('erstream.backends.dpa4c.runtime_ops.dpa4clr_pme_unit_gradient')
            if Path(module.__file__).resolve()!=source_file(self.source_root, SOURCE):raise UnsupportedPlan('unexpected mask-cache module')
            original=unit.readonly_unit_pme_gradients
            @contextmanager
            def factory(output):
                nonlocal lease
                if lease is not None:raise RuntimeError('charge-mask lease already initialized')
                lease=module.ChargeMaskLease(self.evaluator)
                lease.begin()
                with lease.lower_head_priming(Path(output)/'charge-mask'), lease.lower_global(Path(output)/'charge-mask'):
                    # Audit the actual mask-lowered summed-energy source before
                    # forward establishes unit-gradient ownership.
                    with original(output) as ownership:yield ownership
            unit.readonly_unit_pme_gradients=factory
            try:
                with self.base.activate(dict(recipe,execution_schedule=self.base_schedule)) as record:
                    if lease is None:raise RuntimeError('charge-mask factory was not activated')
                    record.update(recipe=dict(recipe),execution_schedule=recipe['execution_schedule'],charge_mask_cache=lease.record)
                    yield record
            finally:
                unit.readonly_unit_pme_gradients=original
                if lease is not None:lease.restore()
        finally:pass  # Package imports leave interpreter search paths unchanged.


def charge_mask_cache_strategy(seed):
    from .lr_strategy_catalog import NativeStrategy
    unit=seed.lowering
    if type(unit) is not UnitPmeGradientLowering or type(unit.base) is not IdentityStrainCudaLowering:
        raise ValueError('qualified readonly-gradient/identity lowering required')
    identity=unit.base;borrow=identity.base
    if type(borrow) is not PmeForceBufferLowering:raise ValueError('caller force-buffer borrowing required')
    base=borrow.base
    clone=type(base)(base.evaluator,source_root=base.source_root,candidate=base.candidate,
        readout_build=base.readout_build,environment=base.environment,config=getattr(base,'config',None),
        output=base.output.with_name(base.output.name+'-charge-mask-cache'))
    parent=UnitPmeGradientLowering(IdentityStrainCudaLowering(
        PmeForceBufferLowering(clone,borrow.base_schedule),identity.base_schedule),unit.base_schedule)
    schedule=seed.recipe['execution_schedule']
    recipe=dict(seed.recipe,execution_schedule=schedule+SUFFIX,
        charge_mask_storage='owned-immutable-bool-retire-global-int64-v1',
        charge_mask_cache_source_sha256=sha(base.source_root/SOURCE),charge_mask_cache_dependency_sha256=dependency())
    sources=dict(seed.source_sha256)
    for name in (SOURCE,BACKEND):sources[name]=sha(base.source_root/name)
    return NativeStrategy(seed.name+'-charge-mask-cache',ChargeMaskCacheLowering(parent,schedule),recipe,sources)


def compile_charge_mask_cache(program,*,max_candidates,include_original=True):
    from .lr_pipeline_compiler import CompiledInferenceProgram
    if type(program) is not CompiledInferenceProgram:raise ValueError('compiled inference program required')
    if type(max_candidates) is not int or max_candidates<1 or type(include_original) is not bool:
        raise ValueError('explicit positive mask-cache budget and boolean retention policy required')
    seeds=[s for s in program.strategies if type(s.lowering) is UnitPmeGradientLowering]
    if (len(program.strategies) if include_original else 0)+len(seeds)>max_candidates:
        raise ValueError('charge-mask compiler candidate budget exceeded')
    strategies=list(program.strategies) if include_original else []
    strategies.extend(charge_mask_cache_strategy(seed) for seed in seeds)
    manifest=deepcopy(program.manifest)
    manifest['charge_mask_cache']=dict(max_candidates=max_candidates,include_original=include_original,
        ownership='immutable owned CPU type snapshot and readonly contiguous device bool mask',
        scope='Retire dedicated global int64 type cache; restore after graph retirement. Frozen species and exclusions only. Opt-in; fidelity, speed and capacity require independent qualification.')
    manifest['candidates']=[dict(name=s.name,implementation=deepcopy(s.recipe),source_sha256=dict(s.source_sha256)) for s in strategies]
    manifest['path']='candidates' if strategies else 'reference'
    return CompiledInferenceProgram(tuple(strategies),manifest,program.source_root)
