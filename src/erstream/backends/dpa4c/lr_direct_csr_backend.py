# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Spatial query lowering composed with the source-guarded streamed pipeline.

Count/fill traversals write canonical CSR directly. Node IDs, global PME dependencies,
local head VJPs and bounded workspace ownership retain the streamed contract.
The composition requires its own complete-step qualification and measured costs.
"""
from contextlib import contextmanager
import importlib
from pathlib import Path

from .resources import source_file

from .lr_inference_executor import UnsupportedPlan
from .lr_spatial_backend import sha
from .lr_streamed_backend import StreamedCudaInferenceLowering, SCHEDULE as BASE_SCHEDULE

SCHEDULE = 'streamed-heads-direct-csr-v1'


def query_sources(source_root):
    from nvalchemiops.neighbors.cell_list import kernels
    from nvalchemiops.torch.neighbors import neighbor_utils
    return {
        'src/erstream/backends/dpa4c/runtime_ops/dpa4clr_direct_csr.py': sha(source_root / 'src/erstream/backends/dpa4c/runtime_ops/dpa4clr_direct_csr.py'),
        'upstream_cell_list_kernels': sha(kernels.__file__),
        'upstream_cell_cache_allocator': sha(neighbor_utils.__file__),
    }


class DirectCsrCudaInferenceLowering(StreamedCudaInferenceLowering):
    def eligible(self, workload, recipe):
        if recipe.get('execution_schedule') != SCHEDULE or recipe.get('neighbor_query') != 'two-pass-direct-csr-v1':
            return 'direct CSR schedule mismatch'
        reason = super().eligible(workload, dict(recipe, execution_schedule=BASE_SCHEDULE))
        if reason is not None:
            return reason
        if recipe.get('neighbor_query_source_sha256') != query_sources(self.source_root):
            return 'direct CSR source identity changed'
        return None

    @contextmanager
    def activate(self, recipe):
        if (recipe.get('execution_schedule') != SCHEDULE
                or recipe.get('neighbor_query') != 'two-pass-direct-csr-v1'
                or recipe.get('neighbor_query_source_sha256') != query_sources(self.source_root)):
            raise UnsupportedPlan('unqualified streamed spatial schedule/source')
        # Runtime helpers belong to this package.
        # Resolve runtime helpers through package imports.
        try:
            module = importlib.import_module('erstream.backends.dpa4c.runtime_ops.dpa4clr_direct_csr')
            if Path(module.__file__).resolve() != source_file(self.source_root, 'src/erstream/backends/dpa4c/runtime_ops/dpa4clr_direct_csr.py'):
                raise UnsupportedPlan('unexpected spatial query lowering module')
            with module.direct_csr(self.output / 'direct-csr-query') as query:
                with super().activate(dict(recipe, execution_schedule=BASE_SCHEDULE)) as record:
                    record['recipe'] = dict(recipe)
                    record['execution_schedule'] = SCHEDULE
                    record['direct_csr'] = query
                    yield record
        finally:
            pass  # Package imports leave interpreter search paths unchanged.


def direct_csr_strategy(base_strategy):
    """Compose structurally eligible components without assigning measured costs."""
    from .lr_strategy_catalog import NativeStrategy
    base = base_strategy.lowering
    if base_strategy.recipe.get('execution_schedule') != BASE_SCHEDULE or not isinstance(base, StreamedCudaInferenceLowering):
        raise ValueError('qualified streamed base strategy required')
    recipe = dict(base_strategy.recipe, execution_schedule=SCHEDULE,
                  neighbor_query='two-pass-direct-csr-v1',
                  neighbor_query_source_sha256=query_sources(base.source_root))
    lowering = DirectCsrCudaInferenceLowering(
        base.evaluator, source_root=base.source_root, candidate=base.candidate,
        readout_build=base.readout_build, environment=base.environment,config=getattr(base,'config',None),
        output=base.output.with_name(base.output.name + '-direct-csr'))
    sources = dict(base_strategy.source_sha256)
    for name in ('src/erstream/backends/dpa4c/runtime_ops/dpa4clr_direct_csr.py',
                 'src/erstream/backends/dpa4c/lr_direct_csr_backend.py'):
        sources[name] = sha(base.source_root / name)
    return NativeStrategy(base_strategy.name + '-direct-csr', lowering, recipe, sources)
