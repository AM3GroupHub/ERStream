# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Opt-in retained-state compiler strategy for scratch-free spatial queries.

Semantics and native descriptor/fitting library are unchanged. Selection requires
its own measured recipe, source identity and execution-schedule registration;
the public factory cannot admit experimental screening costs.
"""
from contextlib import contextmanager
import importlib
from pathlib import Path

from .resources import source_file
from . import file_identity

from .lr_cuda_backend import CudaInferenceLowering
from .lr_inference_executor import UnsupportedPlan

SCHEDULE='retained-heads-cell-order-direct-v1'


def sha(path):
    """SHA-256 of a file; stat-validated cache (per-call guards re-check identities)."""
    return file_identity.sha256(path)


class SpatialCudaInferenceLowering(CudaInferenceLowering):
    def eligible(self, workload, recipe):
        reason=super().eligible(workload,recipe)
        if reason is not None:return reason
        if self.build.get('recompute_state'):
            return 'spatial retained lowering does not implement deferred streamed state'
        if recipe.get('execution_schedule')!=SCHEDULE or recipe.get('neighbor_query')!='cell-order-direct-v1':
            return 'spatial query schedule mismatch'
        from nvalchemiops.neighbors.cell_list import kernels
        expected=recipe.get('neighbor_query_source_sha256',{})
        actual={'src/erstream/backends/dpa4c/runtime_ops/dpa4clr_spatial_direct_query.py':sha(self.source_root/'src/erstream/backends/dpa4c/runtime_ops/dpa4clr_spatial_direct_query.py'),
                'upstream_cell_list_kernels':sha(kernels.__file__)}
        if expected!=actual:return 'spatial query source identity changed'
        return None

    @contextmanager
    def activate(self, recipe):
        # Recheck dependency guards for each activation, including preflight.
        from nvalchemiops.neighbors.cell_list import kernels
        expected=recipe.get('neighbor_query_source_sha256',{})
        actual={'src/erstream/backends/dpa4c/runtime_ops/dpa4clr_spatial_direct_query.py':sha(self.source_root/'src/erstream/backends/dpa4c/runtime_ops/dpa4clr_spatial_direct_query.py'),
                'upstream_cell_list_kernels':sha(kernels.__file__)}
        if expected!=actual or recipe.get('execution_schedule')!=SCHEDULE:
            raise UnsupportedPlan('unqualified spatial query recipe or source identity')
        # Runtime helpers belong to this package.
        # Resolve runtime helpers through package imports.
        try:
            module=importlib.import_module('erstream.backends.dpa4c.runtime_ops.dpa4clr_spatial_direct_query')
            if Path(module.__file__).resolve()!=source_file(self.source_root, 'src/erstream/backends/dpa4c/runtime_ops/dpa4clr_spatial_direct_query.py'):
                raise UnsupportedPlan('unexpected spatial query lowering module')
            with module.spatial_direct_query(self.output/'cell-order-query') as query:
                with super().activate(recipe) as record:
                    record['spatial_query']=query
                    yield record
        finally:pass  # Package imports leave interpreter search paths unchanged.


def spatial_strategy(base_strategy):
    """Derive a structural scheduling candidate, without assigning any costs."""
    from .lr_strategy_catalog import NativeStrategy
    base=base_strategy.lowering
    if base_strategy.recipe.get('recompute_state'):
        raise ValueError('streamed spatial scheduling requires separate qualification')
    from nvalchemiops.neighbors.cell_list import kernels
    recipe=dict(base_strategy.recipe,execution_schedule=SCHEDULE,neighbor_query='cell-order-direct-v1',
        neighbor_query_source_sha256={'src/erstream/backends/dpa4c/runtime_ops/dpa4clr_spatial_direct_query.py':sha(base.source_root/'src/erstream/backends/dpa4c/runtime_ops/dpa4clr_spatial_direct_query.py'),
                                     'upstream_cell_list_kernels':sha(kernels.__file__)})
    lowering=SpatialCudaInferenceLowering(base.evaluator,source_root=base.source_root,candidate=base.candidate,
        environment=base.environment,config=getattr(base,'config',None),output=base.output.with_name(base.output.name+'-cell-order-direct'))
    sources=dict(base_strategy.source_sha256)
    for name in ('src/erstream/backends/dpa4c/runtime_ops/dpa4clr_spatial_direct_query.py','src/erstream/backends/dpa4c/lr_spatial_backend.py'):
        sources[name]=sha(base.source_root/name)
    return NativeStrategy(base_strategy.name+'-cell-order-direct',lowering,recipe,sources)
