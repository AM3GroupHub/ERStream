# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Guarded periodic-image representation as a distinct inference candidate.

No material-name dispatch or automatic cost admission. This strategy requires
composed model fidelity and replicated complete-step evidence before selection.
"""
from contextlib import contextmanager
import importlib
from pathlib import Path

from .resources import source_file

from .lr_inference_executor import UnsupportedPlan
from .lr_source_row_backend import SourceRowCudaInferenceLowering, SCHEDULE as BASE_SCHEDULE
from .lr_spatial_backend import sha

SCHEDULE = 'streamed-heads-periodic-packet-lanes-v1'
SOURCE = 'src/erstream/backends/dpa4c/runtime_ops/dpa4clr_lane_periodic_packets.py'
BACKEND = 'src/erstream/backends/dpa4c/lr_periodic_packet_backend.py'


class PeriodicPacketCudaInferenceLowering(SourceRowCudaInferenceLowering):
    def _packet_guard(self, recipe):
        if recipe.get('execution_schedule') != SCHEDULE:
            return 'unsupported periodic packet schedule'
        if recipe.get('periodic_geometry') != 'exact-int32-images-device-csr-v1':
            return 'unsupported periodic geometry representation'
        if recipe.get('geometry_lanes') != 32 or recipe.get('geometry_degree_bound') != 128:
            return 'unqualified geometry resource bound'
        if recipe.get('periodic_packet_source_sha256') != sha(self.source_root/SOURCE):
            return 'periodic packet source changed'
        if self.build.get('tile_device_vector_origin') is not True:
            return 'device-origin native ABI required'
        if recipe.get('single_stream') is not True:
            return 'periodic packet ownership requires one stream'
        return None

    def eligible(self, workload, recipe):
        reason = self._packet_guard(recipe)
        return reason or super().eligible(workload, dict(recipe, execution_schedule=BASE_SCHEDULE))

    @contextmanager
    def activate(self, recipe):
        reason = self._packet_guard(recipe)
        if reason:
            raise UnsupportedPlan(reason)
        # Runtime helpers belong to this package.
        # Resolve runtime helpers through package imports.
        try:
            module = importlib.import_module('erstream.backends.dpa4c.runtime_ops.dpa4clr_lane_periodic_packets')
            if Path(module.__file__).resolve() != source_file(self.source_root, SOURCE):
                raise UnsupportedPlan('unexpected periodic packet lowering module')
            with module.packet_query() as (current, query):
                with super().activate(dict(recipe, execution_schedule=BASE_SCHEDULE)) as record:
                    with module.regenerated_vector_tiles(current) as tiles:
                        record.update(recipe=dict(recipe), execution_schedule=SCHEDULE,
                                      periodic_geometry=dict(query=query, tiles=tiles),
                                      periodic_geometry_contract={
                                          'owner': 'private canonical neighbor graph',
                                          'representation': 'INT32 images, INT32 source IDs, INT64 CSR; no retained full vectors',
                                          'geometry': 'unchanged FP64 expression followed by FP32 conversion',
                                          'workspace': 'degree_bound*node_tile*3 FP32; current stream; reused after native readers',
                                          'guards': 'image range and row degree checked before publishing geometry',
                                          'overflow': 'explicit rejection; no truncation or silent numerical retry',
                                          'admission': 'separate composed fidelity and replicated measured costs required'})
                        yield record
        finally:
            pass  # Package imports leave interpreter search paths unchanged.


def periodic_packet_strategy(base_strategy):
    from .lr_strategy_catalog import NativeStrategy
    base = base_strategy.lowering
    if type(base) is not SourceRowCudaInferenceLowering or base_strategy.recipe.get('execution_schedule') != BASE_SCHEDULE:
        raise ValueError('matching source-row candidate required')
    if base.build.get('tile_device_vector_origin') is not True:
        raise ValueError('device-origin native artifact required')
    recipe = dict(base_strategy.recipe, execution_schedule=SCHEDULE,
                  periodic_geometry='exact-int32-images-device-csr-v1', geometry_lanes=32,
                  geometry_degree_bound=128, periodic_packet_source_sha256=sha(base.source_root/SOURCE))
    lowering = PeriodicPacketCudaInferenceLowering(base.evaluator, source_root=base.source_root,
        candidate=base.candidate, readout_build=base.readout_build, environment=base.environment,config=getattr(base,'config',None),
        output=base.output.with_name(base.output.name+'-periodic-lanes'))
    sources = dict(base_strategy.source_sha256)
    for name in (SOURCE, BACKEND):
        sources[name] = sha(base.source_root/name)
    return NativeStrategy(base_strategy.name+'-periodic-lanes', lowering, recipe, sources)
