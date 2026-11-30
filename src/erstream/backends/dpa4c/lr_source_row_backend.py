# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Explicit private source-row ABI over the phase-resource inference plan."""
from contextlib import contextmanager
import importlib
import os
from pathlib import Path

from .resources import source_file

from .lr_inference_executor import UnsupportedPlan
from .lr_reciprocal_phase_backend import ReciprocalPhaseCudaInferenceLowering, SCHEDULE as BASE_SCHEDULE
from .lr_spatial_backend import sha
from . import file_identity

SCHEDULE = 'streamed-heads-source-row-v1'
SOURCE = 'src/erstream/backends/dpa4c/runtime_ops/dpa4clr_source_row.py'


class SourceRowCudaInferenceLowering(ReciprocalPhaseCudaInferenceLowering):
    def _source_guard(self, recipe):
        if (recipe.get('execution_schedule') != SCHEDULE
                or recipe.get('edge_index_storage') != 'source-row-implicit-csr-destination-v1'
                or recipe.get('source_row_source_sha256') != sha(self.source_root / SOURCE)):
            return 'source-row recipe/source mismatch'
        if os.environ.get('STO_RECIPROCAL_VALIDATE') == '1':
            return 'explicit endpoint reciprocal diagnostic requires two index rows'
        atomic = self.evaluator.model.atomic_model
        descriptor = atomic.descriptor
        if getattr(atomic, 'pair_excl', None) is not None:
            return 'source-row plan does not support model pair exclusions'
        if getattr(descriptor, 'exclude_types', None):
            return 'source-row plan does not support descriptor pair exclusions'
        from deepmd.kernels.cuda.dpa4c.graph_compress import mega_eligible
        if not descriptor.compress or descriptor.training or not mega_eligible(descriptor):
            return 'source-row plan requires the compressed native descriptor branch'
        # The compressed snapshot resolves charge conditioning into fixed
        # per-type/pair artifacts. The generic edge-condition gather is never
        # entered; the parent still guards the frozen checkpoint and physics.
        # The exact existing native library is already source guarded by the
        # parent. Close this candidate on its audited source-only reader form.
        header = file_identity.read_text(self.candidate / 'dpa4c_graph_compress.cuh')
        kernel = file_identity.read_text(self.candidate / 'dpa4c_graph_compress_kernel.cuh')
        if header.count('edge_index[edge]') != 1:
            return 'native source-index reader contract changed'
        import re
        if len(re.findall(r'edge_index\s*\[', header)) != 1 or re.search(r'\bedges\s*\[', kernel):
            return 'unaudited native endpoint reader'
        return None

    def eligible(self, workload, recipe):
        reason = self._source_guard(recipe)
        return reason or super().eligible(workload, dict(recipe, execution_schedule=BASE_SCHEDULE))

    @contextmanager
    def activate(self, recipe):
        reason = self._source_guard(recipe)
        if reason:
            raise UnsupportedPlan(reason)
        # Runtime helpers belong to this package.
        # Resolve runtime helpers through package imports.
        try:
            module = importlib.import_module('erstream.backends.dpa4c.runtime_ops.dpa4clr_source_row')
            if Path(module.__file__).resolve() != source_file(self.source_root, SOURCE):
                raise UnsupportedPlan('unexpected source-row lowering module')
            with module.source_row_payload() as ownership:
                with super().activate(dict(recipe, execution_schedule=BASE_SCHEDULE)) as record:
                    record.update(recipe=dict(recipe), execution_schedule=SCHEDULE, source_row=ownership)
                    yield record
        finally:
            pass  # Package imports leave interpreter search paths unchanged.


def source_row_strategy(base_strategy):
    from .lr_strategy_catalog import NativeStrategy
    base = base_strategy.lowering
    if type(base) is not ReciprocalPhaseCudaInferenceLowering or base_strategy.recipe.get('execution_schedule') != BASE_SCHEDULE:
        raise ValueError('matching reciprocal-phase base required')
    recipe = dict(base_strategy.recipe, execution_schedule=SCHEDULE,
        edge_index_storage='source-row-implicit-csr-destination-v1',
        source_row_source_sha256=sha(base.source_root / SOURCE))
    lowering = SourceRowCudaInferenceLowering(base.evaluator, source_root=base.source_root,
        candidate=base.candidate, readout_build=base.readout_build, environment=base.environment,config=getattr(base,'config',None),
        output=base.output.with_name(base.output.name + '-source-row'))
    sources = dict(base_strategy.source_sha256)
    for name in (SOURCE, 'src/erstream/backends/dpa4c/lr_source_row_backend.py'):
        sources[name] = sha(base.source_root / name)
    return NativeStrategy(base_strategy.name + '-source-row', lowering, recipe, sources)
