# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Bounded composite compiler candidates; measured admission remains separate."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from .lr_composite_backend import ResourcePasses, composite_resource_strategy
from .lr_direct_csr_backend import DirectCsrCudaInferenceLowering, SCHEDULE
from .lr_spatial_backend import sha
from .lr_strategy_catalog import NativeStrategy

DEFAULT_PASSES = (
    ResourcePasses(),
    ResourcePasses(optional_tuning_reserve_bytes=134217728),
    ResourcePasses(fitting_subtile_nodes=16384),
    ResourcePasses(optional_tuning_reserve_bytes=134217728, fitting_subtile_nodes=16384),
)


def generate_resource_strategies(base_strategy, *, output, passes=DEFAULT_PASSES, max_candidates=4):
    """Generate distinct guarded programs, without estimating costs or eligibility.

    The supplied base must be a direct-CSR structural candidate. Checkpoint,
    physical and workload guards still execute at preflight. Unsupported models
    and unmeasured plans are not automatically enabled by this catalog.
    """
    options=tuple(passes)
    if type(max_candidates) is not int or max_candidates < 1 or not options or len(options)>max_candidates:
        raise ValueError('resource candidate budget exceeded')
    if any(type(p) is not ResourcePasses for p in options):
        raise ValueError('explicit ResourcePasses required')
    keys=[hashlib.sha256(json.dumps(asdict(p),sort_keys=True,separators=(',',':')).encode()).hexdigest() for p in options]
    if len(set(keys))!=len(keys):raise ValueError('duplicate resource programs')
    base=base_strategy.lowering
    if type(base) is not DirectCsrCudaInferenceLowering or base_strategy.recipe.get('execution_schedule')!=SCHEDULE:
        raise ValueError('direct CSR base required')
    strategies=[]
    for key,p in zip(keys,options):
        # Every generated program owns a distinct producer/artifact directory;
        # simultaneous activation is unsupported, but sequential tuning is safe.
        isolated=DirectCsrCudaInferenceLowering(base.evaluator,source_root=base.source_root,
            candidate=base.candidate,readout_build=base.readout_build,environment=base.environment,config=getattr(base,'config',None),
            output=Path(output)/key)
        seed=NativeStrategy(base_strategy.name,isolated,dict(base_strategy.recipe),dict(base_strategy.source_sha256))
        strategy=composite_resource_strategy(seed,p)
        strategy.name+='-'+key[:16]
        strategy.source_sha256['src/erstream/backends/dpa4c/lr_resource_catalog.py']=sha(base.source_root/'src/erstream/backends/dpa4c/lr_resource_catalog.py')
        strategies.append(strategy)
    return strategies,dict(generated=[dict(name=s.name,implementation=s.recipe,output=str(s.lowering.output)) for s in strategies],
        scope='Bounded structural candidate generation only; separate fidelity and replicated cost admission required')
