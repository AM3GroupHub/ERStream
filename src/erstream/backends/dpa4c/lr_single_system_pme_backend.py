# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Opt-in native unbatched PME specialization for whole-system inference."""
from contextlib import contextmanager
from copy import deepcopy
import importlib
import importlib.util
from pathlib import Path

from .resources import source_file

from .lr_charge_mask_cache_backend import ChargeMaskCacheLowering,charge_mask_cache_strategy
from .lr_inference_executor import UnsupportedPlan
from .lr_spatial_backend import sha
from .lr_strategy_catalog import NativeStrategy

SOURCE='src/erstream/backends/dpa4c/runtime_ops/dpa4clr_single_system_pme.py'
BACKEND='src/erstream/backends/dpa4c/lr_single_system_pme_backend.py'
SUFFIX='-single-system-pme-v1'


def dependency():
    path=Path(importlib.util.find_spec('deepmd_lr.lr.term').origin)
    return {str(path):sha(path)}


class SingleSystemPmeLowering:
    def __init__(self,base,base_schedule):self.base=base;self.base_schedule=base_schedule
    def __getattr__(self,name):return getattr(self.base,name)

    def _guard(self,recipe):
        if recipe.get('execution_schedule')!=self.base_schedule+SUFFIX:return 'single-system PME schedule mismatch'
        if recipe.get('pme_batch_layout')!='native-single-system-no-atom-batch-ids-v1':return 'PME batch contract mismatch'
        if recipe.get('single_system_pme_source_sha256')!=sha(self.source_root/SOURCE):return 'single-system PME source changed'
        if recipe.get('single_system_pme_dependency_sha256')!=dependency():return 'native PME term source changed'
        ev=self.evaluator;term=ev.long_range_energy
        if (not ev._whole_system or len(ev.devices)!=1 or term.method!='pme'
                or term.slab_correction or not all(term.pbc)):return 'single periodic native PME system required'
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
            helper=importlib.import_module('erstream.backends.dpa4c.runtime_ops.dpa4clr_single_system_pme')
            if Path(helper.__file__).resolve()!=source_file(self.source_root, SOURCE):raise UnsupportedPlan('unexpected PME helper')
            with helper.single_system_pme(self.evaluator.long_range_energy,self.output/'single-system-pme') as ownership:
                with self.base.activate(dict(recipe,execution_schedule=self.base_schedule)) as record:
                    record.update(recipe=dict(recipe),execution_schedule=recipe['execution_schedule'],single_system_pme=ownership)
                    yield record
        finally:pass  # Package imports leave interpreter search paths unchanged.


def single_system_pme_strategy(seed):
    if type(seed.lowering) is not ChargeMaskCacheLowering:raise ValueError('qualified owned-mask lifetime plan required')
    # Reuse the mask compiler's structural clone; do not share mutable graph
    # owners or activation receipts between retained alternatives.
    base_recipe=dict(seed.recipe,execution_schedule=seed.lowering.base_schedule)
    for key in ('charge_mask_storage','charge_mask_cache_source_sha256','charge_mask_cache_dependency_sha256'):base_recipe.pop(key)
    base_sources={name:digest for name,digest in seed.source_sha256.items()
        if name not in ('src/erstream/backends/dpa4c/runtime_ops/dpa4clr_charge_mask_cache.py','src/erstream/backends/dpa4c/lr_charge_mask_cache_backend.py')}
    clone=charge_mask_cache_strategy(NativeStrategy(seed.name+'-clone',seed.lowering.base,base_recipe,base_sources))
    recipe=dict(clone.recipe,execution_schedule=clone.recipe['execution_schedule']+SUFFIX,
        pme_batch_layout='native-single-system-no-atom-batch-ids-v1',single_system_pme_source_sha256=sha(seed.lowering.source_root/SOURCE),
        single_system_pme_dependency_sha256=dependency())
    sources=dict(clone.source_sha256)
    for name in (SOURCE,BACKEND):sources[name]=sha(seed.lowering.source_root/name)
    return NativeStrategy(seed.name+'-single-system-pme',SingleSystemPmeLowering(clone.lowering,clone.recipe['execution_schedule']),recipe,sources)


def compile_single_system_pme(program,*,max_candidates,include_original=True):
    from .lr_pipeline_compiler import CompiledInferenceProgram
    if type(program) is not CompiledInferenceProgram:raise ValueError('compiled inference program required')
    if type(max_candidates) is not int or max_candidates<1 or type(include_original) is not bool:raise ValueError('explicit candidate budget required')
    seeds=[seed for seed in program.strategies if type(seed.lowering) is ChargeMaskCacheLowering]
    if (len(program.strategies) if include_original else 0)+len(seeds)>max_candidates:raise ValueError('single-system PME budget exceeded')
    strategies=list(program.strategies) if include_original else []
    strategies.extend(single_system_pme_strategy(seed) for seed in seeds)
    manifest=deepcopy(program.manifest)
    manifest['single_system_pme']=dict(max_candidates=max_candidates,include_original=include_original,
        scope='Single periodic system only; eliminate all-zero batch IDs via native unbatched spread/gather. Fixed mesh, conversion, self correction and observables retained. Experimental, separate fidelity and resource qualification required.')
    manifest['candidates']=[dict(name=seed.name,implementation=deepcopy(seed.recipe),source_sha256=dict(seed.source_sha256)) for seed in strategies]
    manifest['path']='candidates' if strategies else 'reference'
    return CompiledInferenceProgram(tuple(strategies),manifest,program.source_root)
