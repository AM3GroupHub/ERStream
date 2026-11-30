# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Explicit private mask-free CSR strategy with guarded nullable native readers."""
from contextlib import contextmanager
import importlib
from pathlib import Path

from .resources import source_file
import re

from .lr_inference_executor import UnsupportedPlan
from .lr_edge_slack_backend import EdgeSlackCudaInferenceLowering, SCHEDULE as BASE_SCHEDULE
from .lr_spatial_backend import sha
from . import file_identity

SCHEDULE = 'streamed-heads-periodic-packet-implicit-prefix-mask-v1'
SOURCE = 'src/erstream/backends/dpa4c/runtime_ops/dpa4clr_prefix_mask.py'
BACKEND = 'src/erstream/backends/dpa4c/lr_prefix_mask_backend.py'


class PrefixMaskCudaInferenceLowering(EdgeSlackCudaInferenceLowering):
    def _prefix_guard(self, recipe):
        if recipe.get('execution_schedule') != SCHEDULE:
            return 'unsupported prefix-mask schedule'
        if recipe.get('edge_mask_storage') != 'implicit-csr-prefix-v1':
            return 'unsupported edge-mask storage'
        if recipe.get('prefix_mask_source_sha256') != sha(self.source_root / SOURCE):
            return 'prefix-mask source changed'
        cpp = file_identity.read_text(self.candidate / 'dpa4c_graph_compress.cu')
        nullable = (r'arguments\.edge_mask\s*=\s*payload\.edge_mask\.numel\(\)\s*!=\s*0\s*'
                    r'\?\s*payload\.edge_mask\.data_ptr<bool>\(\)\s*:\s*nullptr\s*;')
        if len(re.findall(nullable, cpp)) != 1:
            return 'nullable native mask ABI required'
        kernel = file_identity.read_text(self.candidate / 'dpa4c_graph_compress_kernel.cuh')
        reads = re.findall(r'if\s*\(\s*args\.edge_mask(?:\s*!=\s*nullptr)?\s*&&\s*'
                           r'!\s*args\.edge_mask\[edge\]\s*\)', kernel)
        if len(reads) != 3 or kernel.count('args.edge_mask') != 2*len(reads):
            return 'unaudited native mask reader'
        if recipe.get('single_stream') is not True:
            return 'audited prefix-mask path requires a single stream'
        return None

    def eligible(self, workload, recipe):
        reason = self._prefix_guard(recipe)
        return reason or super().eligible(workload, dict(recipe, execution_schedule=BASE_SCHEDULE))

    @contextmanager
    def activate(self, recipe):
        reason = self._prefix_guard(recipe)
        if reason:
            raise UnsupportedPlan(reason)
        # Runtime helpers belong to this package.
        # Resolve runtime helpers through package imports.
        try:
            module = importlib.import_module('erstream.backends.dpa4c.runtime_ops.dpa4clr_prefix_mask')
            if Path(module.__file__).resolve() != source_file(self.source_root, SOURCE):
                raise UnsupportedPlan('unexpected prefix-mask module')
            with module.implicit_prefix_mask() as prefix:
                with super().activate(dict(recipe, execution_schedule=BASE_SCHEDULE)) as record:
                    record.update(recipe=dict(recipe), execution_schedule=SCHEDULE,
                                  implicit_prefix_mask=prefix)
                    yield record
        finally:
            pass  # Package imports leave interpreter search paths unchanged.


def prefix_mask_strategy(base_strategy):
    from .lr_strategy_catalog import NativeStrategy
    base = base_strategy.lowering
    if type(base) is not EdgeSlackCudaInferenceLowering:
        raise ValueError('matching one-percent edge-slack candidate required')
    if base_strategy.recipe.get('execution_schedule') != BASE_SCHEDULE:
        raise ValueError('matching edge-slack schedule required')
    recipe = dict(base_strategy.recipe, execution_schedule=SCHEDULE,
                  edge_mask_storage='implicit-csr-prefix-v1',
                  prefix_mask_source_sha256=sha(base.source_root / SOURCE))
    lowering = PrefixMaskCudaInferenceLowering(base.evaluator, source_root=base.source_root,
        candidate=base.candidate, readout_build=base.readout_build, environment=base.environment,config=getattr(base,'config',None),
        output=base.output.with_name(base.output.name + '-implicit-mask'))
    sources = dict(base_strategy.source_sha256)
    for name in (SOURCE, BACKEND):
        sources[name] = sha(base.source_root / name)
    return NativeStrategy(base_strategy.name + '-implicit-mask', lowering, recipe, sources)
