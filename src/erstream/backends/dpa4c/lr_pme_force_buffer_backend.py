# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Guarded caller-output reuse for the independently measured PME gather peak."""
from contextlib import contextmanager
import importlib
from pathlib import Path

from .resources import source_file

from .lr_inference_executor import UnsupportedPlan
from .lr_prefix_mask_backend import PrefixMaskCudaInferenceLowering
from .lr_segmented_edge_backend import SegmentedEdgeCudaInferenceLowering
from .lr_spatial_backend import sha

SOURCE='src/erstream/backends/dpa4c/runtime_ops/dpa4clr_pme_force_buffer.py'
BACKEND='src/erstream/backends/dpa4c/lr_pme_force_buffer_backend.py'
SUFFIX='-pme-force-buffer-v1'


class PmeForceBufferLowering:
    def __init__(self,base,base_schedule):
        self.base=base;self.base_schedule=base_schedule

    def __getattr__(self,name):
        return getattr(self.base,name)

    def _guard(self,recipe):
        if recipe.get('execution_schedule')!=self.base_schedule+SUFFIX:
            return 'PME force buffer schedule mismatch'
        if recipe.get('pme_force_output')!='borrow-caller-force-until-gradient-consumed-v1':
            return 'PME force buffer ownership mismatch'
        if recipe.get('pme_force_buffer_source_sha256')!=sha(self.source_root/SOURCE):
            return 'PME force buffer source changed'
        if not recipe.get('single_stream') or recipe.get('final_accumulation')!='float64':
            return 'PME force buffer requires the single-stream FP64 contract'
        if recipe.get('inverse_fft_storage')!='consume-spectrum-pitched-gather-v1':
            return 'PME force buffer requires the owned inverse/gather schedule'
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
            module=importlib.import_module('erstream.backends.dpa4c.runtime_ops.dpa4clr_pme_force_buffer')
            if Path(module.__file__).resolve()!=source_file(self.source_root, SOURCE):
                raise UnsupportedPlan('unexpected PME force buffer module')
            proof=self.output/('pme-force-buffer-'+str(len(self.activations)))
            with module.borrowed_pme_force_buffer(self.evaluator,proof) as ownership:
                with self.base.activate(dict(recipe,execution_schedule=self.base_schedule)) as record:
                    record.update(recipe=dict(recipe),execution_schedule=recipe['execution_schedule'],pme_force_buffer=ownership)
                    yield record
        finally:pass  # Package imports leave interpreter search paths unchanged.


def pme_force_buffer_strategy(seed):
    from .lr_strategy_catalog import NativeStrategy
    base=seed.lowering
    if type(base) not in (PrefixMaskCudaInferenceLowering,SegmentedEdgeCudaInferenceLowering):
        raise ValueError('audited implicit-mask single-stream lowering required')
    schedule=seed.recipe['execution_schedule']
    clone=type(base)(base.evaluator,source_root=base.source_root,candidate=base.candidate,
        readout_build=base.readout_build,environment=base.environment,config=getattr(base,'config',None),
        output=base.output.with_name(base.output.name+'-pme-force-buffer'))
    recipe=dict(seed.recipe,execution_schedule=schedule+SUFFIX,
        pme_force_output='borrow-caller-force-until-gradient-consumed-v1',
        pme_force_buffer_source_sha256=sha(base.source_root/SOURCE))
    lowering=PmeForceBufferLowering(clone,schedule)
    sources=dict(seed.source_sha256)
    for name in (SOURCE,BACKEND):sources[name]=sha(base.source_root/name)
    return NativeStrategy(seed.name+'-pme-force-buffer',lowering,recipe,sources)


def compile_pme_force_buffers(program, *, max_candidates, include_unborrowed=True):
    """Extend a compiled menu with source-guarded output-borrow schedules."""
    from copy import deepcopy
    from .lr_pipeline_compiler import CompiledInferenceProgram
    if type(program) is not CompiledInferenceProgram:
        raise ValueError('compiled inference program required')
    if type(max_candidates) is not int or max_candidates<1 or type(include_unborrowed) is not bool:
        raise ValueError('explicit positive force-buffer budget and boolean retention policy required')
    seeds=[s for s in program.strategies if type(s.lowering) in
        (PrefixMaskCudaInferenceLowering,SegmentedEdgeCudaInferenceLowering)]
    count=(len(program.strategies) if include_unborrowed else 0)+len(seeds)
    if count>max_candidates:raise ValueError('PME force-buffer compiler budget exceeded')
    strategies=list(program.strategies) if include_unborrowed else []
    rejected=[]
    for seed in seeds:
        strategy=pme_force_buffer_strategy(seed)
        reason=strategy.lowering._guard(strategy.recipe)
        if reason:rejected.append(dict(name=seed.name,reason=reason))
        else:strategies.append(strategy)
    manifest=deepcopy(program.manifest)
    manifest['pme_force_buffer']=dict(max_candidates=max_candidates,include_unborrowed=include_unborrowed,
        rejected=rejected,borrowed_storage='dedicated caller force output',
        lifetime='previous caller force consumed; PME cached gradients independent; final assembly follows gradient consumption',
        scope='Explicit opt-in source-guarded single-stream resource candidates; no estimated costs or automatic admission.')
    manifest['candidates']=[dict(name=s.name,implementation=deepcopy(s.recipe),
        source_sha256=deepcopy(s.source_sha256)) for s in strategies]
    manifest['path']='candidates' if strategies else 'reference'
    return CompiledInferenceProgram(tuple(strategies),manifest,program.source_root)
