# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Experimental wide-edge ABI with segmented Warp arrays and INT32 node IDs."""
from contextlib import contextmanager
from dataclasses import replace
import importlib
import importlib.util
from pathlib import Path

from .resources import source_file

from .lr_inference_executor import UnsupportedPlan
from .lr_prefix_mask_backend import PrefixMaskCudaInferenceLowering, SCHEDULE as BASE_SCHEDULE
from .lr_spatial_backend import sha
from . import file_identity

SCHEDULE = 'streamed-heads-periodic-packet-segmented-edges-v1'
LAYOUT = 'canonical-int32-segmented-edges-v1'
SOURCE = 'src/erstream/backends/dpa4c/runtime_ops/dpa4clr_segmented_edges.py'
BACKEND = 'src/erstream/backends/dpa4c/lr_segmented_edge_backend.py'


def warp_addressing_identity():
    package = Path(importlib.util.find_spec('warp').origin).parent
    return {name: sha(package / name) for name in ('_src/types.py', 'native/array.h')}


class SegmentedEdgeCudaInferenceLowering(PrefixMaskCudaInferenceLowering):
    def _segment_guard(self, recipe):
        if recipe.get('execution_schedule') != SCHEDULE or recipe.get('edge_addressing') != LAYOUT:
            return 'unsupported segmented-edge ABI'
        if recipe.get('edge_segment_width') != 2**20 or recipe.get('edge_slot_limit_exclusive') != 2**40:
            return 'unqualified segmented-edge bounds'
        if recipe.get('segmented_edge_source_sha256') != sha(self.source_root / SOURCE):
            return 'segmented-edge source changed'
        if recipe.get('segmented_warp_addressing_sha256') != warp_addressing_identity():
            return 'segmented Warp addressing ABI changed'
        import ctypes
        if ctypes.sizeof(ctypes.c_long) != 8:
            return 'native canonical edge offsets require 64-bit long'
        header = file_identity.read_text(self.candidate / 'dpa4c_graph_compress_launch.h')
        if 'long edge_count = 0;' not in header or 'const long* destination_row_ptr' not in header:
            return 'unaudited native wide-edge count/CSR ABI'
        return None

    def eligible(self, workload, recipe):
        reason = self._segment_guard(recipe)
        if reason:
            return reason
        # The existing preflight explicitly asks eligibility for its cold
        # canonical-int32 key. Prepared and live keys carry the distinct ABI.
        if workload.graph_layout not in ('canonical-int32', LAYOUT):
            return 'segmented-edge graph layout mismatch'
        if workload.nodes >= 2**31 or workload.edge_slots >= 2**40:
            return 'segmented-edge capacity/node bound exceeded'
        return super().eligible(replace(workload, graph_layout='canonical-int32'),
            dict(recipe, execution_schedule=BASE_SCHEDULE, edge_slot_limit_exclusive=2**31))

    @contextmanager
    def activate(self, recipe):
        reason = self._segment_guard(recipe)
        if reason:
            raise UnsupportedPlan(reason)
        # Runtime helpers belong to this package.
        # Resolve runtime helpers through package imports.
        try:
            module = importlib.import_module('erstream.backends.dpa4c.runtime_ops.dpa4clr_segmented_edges')
            if Path(module.__file__).resolve() != source_file(self.source_root, SOURCE):
                raise UnsupportedPlan('unexpected segmented-edge module')
            directory = self.output / ('segmented-' + str(len(self.activations)))
            with module.segmented_edge_arrays(directory) as segments:
                with super().activate(dict(recipe, execution_schedule=BASE_SCHEDULE,
                                            edge_slot_limit_exclusive=2**31)) as record:
                    record.update(recipe=dict(recipe), execution_schedule=SCHEDULE, segmented_edges=segments)
                    record['graph_capacity_guard'].update(effective_edge_slot_limit_exclusive=2**40,
                        scope='Intermediate parent INT32 guard is superseded by the final segmented producer guard; parent source record retained.')
                    yield record
        finally:
            pass  # Package imports leave interpreter search paths unchanged.


def segmented_edge_strategy(base_strategy):
    from .lr_strategy_catalog import NativeStrategy
    base = base_strategy.lowering
    if type(base) is not PrefixMaskCudaInferenceLowering or base_strategy.recipe.get('execution_schedule') != BASE_SCHEDULE:
        raise ValueError('matching implicit-prefix-mask strategy required')
    recipe = dict(base_strategy.recipe, execution_schedule=SCHEDULE, edge_addressing=LAYOUT,
        edge_segment_width=2**20, edge_slot_limit_exclusive=2**40,
        segmented_edge_source_sha256=sha(base.source_root / SOURCE),
        segmented_warp_addressing_sha256=warp_addressing_identity())
    lowering = SegmentedEdgeCudaInferenceLowering(base.evaluator, source_root=base.source_root,
        candidate=base.candidate, readout_build=base.readout_build, environment=base.environment,config=getattr(base,'config',None),
        output=base.output.with_name(base.output.name + '-segmented'))
    sources = dict(base_strategy.source_sha256)
    for name in (SOURCE, BACKEND):
        sources[name] = sha(base.source_root / name)
    return NativeStrategy(base_strategy.name + '-segmented', lowering, recipe, sources)


@contextmanager
def segmented_runtime_provider():
    """Add a distinct key only for the audited segmented private producer."""
    from . import lr_runtime_key as runtime
    original = runtime.EvaluatorRuntimeKey
    class SegmentedRuntimeKey(original):
        def _consume_prepared_key(self, positions, key):
            parts = self.ev._partitions
            if parts is not None and len(parts) == 1:
                graph = parts[0].neighbor_list_on(self.ev.home)
                if (graph is not None and graph.__class__.__module__ == 'erstream.backends.dpa4c.runtime_ops._generated_destination_nlist'
                        and getattr(graph, '_segmented_edges', False)
                        and getattr(graph, '_identity', False) and graph.n_node == self.ev.n_atoms
                        and graph.capacity < 2**40 and graph.capacity % 2**20 == 0):
                    key = replace(key, graph_layout=LAYOUT)
            return super()._consume_prepared_key(positions, key)
    runtime.EvaluatorRuntimeKey = SegmentedRuntimeKey
    try:
        yield
    finally:
        runtime.EvaluatorRuntimeKey = original
