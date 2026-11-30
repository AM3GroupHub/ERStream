# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Opt-in wide-edge variants of a compiled, guarded implicit-mask pipeline.

Segmentation changes address representation only. It is a capacity candidate,
not default enablement, cost extrapolation or OOM admission. Existing flat
variants remain available for the speed frontier.
"""
from copy import deepcopy
from dataclasses import replace

from .lr_pipeline_compiler import CompiledInferenceProgram
from .lr_runtime_key import EvaluatorRuntimeKey
from .lr_segmented_edge_backend import segmented_edge_strategy, LAYOUT, BASE_SCHEDULE
from .lr_spatial_backend import sha

SOURCE='src/erstream/backends/dpa4c/lr_pipeline_capacity_catalog.py'


class PipelineEvaluatorRuntimeKey(EvaluatorRuntimeKey):
    """Recognize the actual flat/segmented producer without class monkeypatches.

    All parent checkpoint, physics, environment and prepared-key invalidation
    remains active. Only a source-guarded private producer with the segmented
    marker and compatible storage bounds receives the distinct layout key.
    """
    def _consume_prepared_key(self, positions, key):
        parts=self.ev._partitions
        if parts is not None and len(parts)==1:
            graph=parts[0].neighbor_list_on(self.ev.home)
            if (graph is not None and graph.__class__.__module__=='erstream.backends.dpa4c.runtime_ops._generated_destination_nlist'
                    and getattr(graph,'_segmented_edges',False)
                    and getattr(graph,'_identity',False) and graph.n_node==self.ev.n_atoms
                    and 0<graph.capacity<2**40 and graph.capacity%2**20==0
                    and graph.n_node<2**31):
                key=replace(key,graph_layout=LAYOUT)
                self.last_details['graph_layout']=LAYOUT
        return super()._consume_prepared_key(positions,key)


def compile_capacity_variants(program, *, max_candidates, include_flat=True):
    """Generate a bounded menu from actual eligible implicit-mask seeds.

    The caller must use PipelineEvaluatorRuntimeKey for segmented preflight and
    execution. Selection remains exact-workload measured-cache selection; no
    unknown-workload or unmeasured speed/capacity preference is invented here.
    """
    if type(program) is not CompiledInferenceProgram:
        raise ValueError('compiled inference program required')
    if type(max_candidates) is not int or max_candidates<1 or type(include_flat) is not bool:
        raise ValueError('explicit positive capacity menu budget and boolean flat policy required')
    seeds=[s for s in program.strategies if s.recipe.get('execution_schedule')==BASE_SCHEDULE]
    count=(len(program.strategies) if include_flat else 0)+len(seeds)
    if count>max_candidates:
        raise ValueError('capacity compiler candidate budget exceeded')
    manifest=deepcopy(program.manifest)
    manifest['capacity_addressing']=dict(source_sha256=sha(program.source_root/SOURCE),
        runtime_provider='PipelineEvaluatorRuntimeKey',max_candidates=max_candidates,
        include_flat=include_flat,rejected=[],scope='Distinct address ABI only; actual graph sizing, '
        'fidelity, repeated measured costs and capacity are separate gates.')
    candidates=list(program.strategies) if include_flat else []
    for seed in seeds:
        strategy=segmented_edge_strategy(seed)
        reason=strategy.lowering._segment_guard(strategy.recipe)
        if reason:
            manifest['capacity_addressing']['rejected'].append(dict(name=seed.name,reason=reason))
            continue
        strategy.source_sha256[SOURCE]=sha(program.source_root/SOURCE)
        candidates.append(strategy)
    manifest['candidates']=[dict(name=s.name,implementation=deepcopy(s.recipe),
                               source_sha256=deepcopy(s.source_sha256)) for s in candidates]
    manifest['path']='candidates' if candidates else 'reference'
    return CompiledInferenceProgram(tuple(candidates),manifest,program.source_root)
