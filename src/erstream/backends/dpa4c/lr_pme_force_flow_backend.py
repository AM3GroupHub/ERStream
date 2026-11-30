# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Experimental last-use flow of a private PME force through cached VJP and output."""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import importlib
from pathlib import Path

from .resources import source_file

from .lr_inference_executor import UnsupportedPlan
from .lr_byte_image_packets_backend import ByteImagePacketLowering,byte_image_packet_strategy
from .lr_spatial_backend import sha
from .lr_strategy_catalog import NativeStrategy

SOURCE='src/erstream/backends/dpa4c/runtime_ops/dpa4clr_pme_force_flow.py'
BACKEND='src/erstream/backends/dpa4c/lr_pme_force_flow_backend.py'
SUFFIX='-owned-pme-force-flow-v1'


class PmeForceFlowLowering:
    def __init__(self,base,base_schedule):self.base=base;self.base_schedule=base_schedule
    def __getattr__(self,name):return getattr(self.base,name)
    def _guard(self,recipe):
        if recipe.get('execution_schedule')!=self.base_schedule+SUFFIX:return 'PME cached-force schedule mismatch'
        if recipe.get('pme_force_flow_storage')!='private-owned-cached-to-output-v1':return 'private force ownership contract mismatch'
        if recipe.get('pme_force_flow_source_sha256')!=sha(self.source_root/SOURCE):return 'cached force alias source changed'
        if recipe.get('pme_force_flow_dependency_sha256')!=sha(self.source_root/'src/erstream/backends/dpa4c/runtime_ops/dpa4clr_pme_cached_force_alias.py'):return 'force flow dependency changed'
        if not recipe.get('single_stream') or recipe.get('final_accumulation')!='float64':return 'single-stream FP64 cached force required'
        return None
    def eligible(self,workload,recipe):
        return self._guard(recipe) or self.base.eligible(workload,dict(recipe,execution_schedule=self.base_schedule))
    @contextmanager
    def activate(self,recipe):
        reason=self._guard(recipe)
        if reason:raise UnsupportedPlan(reason)
        # Package imports do not modify interpreter search paths.
        try:
            helper=importlib.import_module('erstream.backends.dpa4c.runtime_ops.dpa4clr_pme_force_flow')
            if Path(helper.__file__).resolve()!=source_file(self.source_root, SOURCE):raise UnsupportedPlan('unexpected cached-force helper')
            with helper.owned_pme_force_flow(self.evaluator,self.output/'owned-pme-force-flow') as ownership:
                with self.base.activate(dict(recipe,execution_schedule=self.base_schedule)) as record:
                    record.update(recipe=dict(recipe),execution_schedule=recipe['execution_schedule'],pme_force_flow=ownership)
                    yield record
        finally:pass  # Package imports leave interpreter search paths unchanged.


def pme_force_flow_strategy(seed):
    if type(seed.lowering) is not ByteImagePacketLowering:raise ValueError('qualified exact byte-image lowering required')
    recipe=dict(seed.recipe,execution_schedule=seed.lowering.base_schedule)
    for key in ('periodic_image_storage','byte_image_packets_source_sha256'):recipe.pop(key)
    sources={name:digest for name,digest in seed.source_sha256.items()
        if name not in ('src/erstream/backends/dpa4c/runtime_ops/dpa4clr_byte_image_packets.py','src/erstream/backends/dpa4c/lr_byte_image_packets_backend.py')}
    clone=byte_image_packet_strategy(NativeStrategy(seed.name+'-clone',seed.lowering.base,recipe,sources))
    # Structural cloning retains distinct mutable graph owners. Bound the new
    # leaf's directory component independently of nested human-readable names.
    leaf=clone.lowering
    while 'base' in vars(leaf):leaf=leaf.base
    leaf.output=leaf.output.with_name('force-flow-'+hashlib.sha256(seed.name.encode()).hexdigest()[:24])
    recipe=dict(clone.recipe,execution_schedule=clone.recipe['execution_schedule']+SUFFIX,
        pme_force_flow_storage='private-owned-cached-to-output-v1',pme_force_flow_dependency_sha256=sha(seed.lowering.source_root/'src/erstream/backends/dpa4c/runtime_ops/dpa4clr_pme_cached_force_alias.py'),pme_force_flow_source_sha256=sha(seed.lowering.source_root/SOURCE))
    sources=dict(clone.source_sha256)
    for name in (SOURCE,BACKEND,'src/erstream/backends/dpa4c/runtime_ops/dpa4clr_pme_cached_force_alias.py'):sources[name]=sha(seed.lowering.source_root/name)
    return NativeStrategy(seed.name+'-owned-force-flow',PmeForceFlowLowering(clone.lowering,clone.recipe['execution_schedule']),recipe,sources)


def compile_pme_force_flow(program,*,max_candidates,include_original=True):
    from .lr_pipeline_compiler import CompiledInferenceProgram
    if type(program) is not CompiledInferenceProgram:raise ValueError('compiled inference program required')
    if type(max_candidates) is not int or max_candidates<1 or type(include_original) is not bool:raise ValueError('explicit candidate budget required')
    seeds=[seed for seed in program.strategies if type(seed.lowering) is ByteImagePacketLowering]
    if (len(program.strategies) if include_original else 0)+len(seeds)>max_candidates:raise ValueError('cached force alias budget exceeded')
    strategies=list(program.strategies) if include_original else []
    strategies.extend(pme_force_flow_strategy(seed) for seed in seeds)
    manifest=deepcopy(program.manifest)
    manifest['pme_force_flow']=dict(max_candidates=max_candidates,include_original=include_original,
        scope='Own the fresh private PME force through negative cached first gradient and positive returned LR force after the complete backward. Both last-reader proofs and runtime storage identity are mandatory. Protected caller/input/other-gradient storage is never donated. Separate medium fidelity and finite capacity qualification required.')
    manifest['candidates']=[dict(name=seed.name,implementation=deepcopy(seed.recipe),source_sha256=dict(seed.source_sha256)) for seed in strategies]
    manifest['path']='candidates' if strategies else 'reference'
    return CompiledInferenceProgram(tuple(strategies),manifest,program.source_root)
