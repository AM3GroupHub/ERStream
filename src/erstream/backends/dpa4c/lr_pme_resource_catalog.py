# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Bounded structural PME lifetime plans; measured admission remains mandatory."""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

from .lr_resource_catalog import generate_resource_strategies
from .lr_composite_backend import ResourcePasses
from .lr_padded_fft_backend import padded_fft_strategy
from .lr_fused_spectrum_backend import fused_spectrum_strategy
from .lr_fitting_liveness_backend import fitting_liveness_strategy
from .lr_inverse_arena_backend import inverse_arena_strategy
from .lr_miller_liveness_backend import miller_liveness_strategy
from .lr_miller_inverse_arena_backend import miller_inverse_arena_strategy
from .lr_reciprocal_phase_backend import reciprocal_phase_strategy
from .lr_spatial_backend import sha


@dataclass(frozen=True)
class PmeLifetimePlan:
    metadata: str
    inverse: str

    def validate(self):
        if (self.metadata,self.inverse) not in {
            ('retained','native'),('miller-retirement','native'),
            ('miller-retirement','arena'),('phase-regeneration','arena'),
        }:
            raise ValueError('unsupported PME lifetime composition')


DEFAULT_PME_PLANS=(PmeLifetimePlan('retained','native'),
                   PmeLifetimePlan('miller-retirement','native'),
                   PmeLifetimePlan('miller-retirement','arena'),
                   PmeLifetimePlan('phase-regeneration','arena'))


def generate_pme_resource_strategies(base_strategy,*,output,plans=DEFAULT_PME_PLANS,max_candidates=4):
    """Generate isolated programs for the existing measured structural family.

    No material-based dispatch or estimated cost is used. These programs still
    require reference fidelity and independent whole-step measurements before
    a tuner can admit them. Every native/model/source guard remains active.
    """
    options=tuple(plans)
    if type(max_candidates) is not int or max_candidates<1 or not options or len(options)>max_candidates:
        raise ValueError('PME candidate budget exceeded')
    for option in options:
        if type(option) is not PmeLifetimePlan:raise ValueError('explicit PME lifetime plans required')
        option.validate()
    if len(set(options))!=len(options):raise ValueError('duplicate PME lifetime plans')
    strategies=[]
    for option in options:
        key=hashlib.sha256(json.dumps(asdict(option),sort_keys=True,separators=(',',':')).encode()).hexdigest()
        seeds,_=generate_resource_strategies(base_strategy,output=Path(output)/key,
            passes=(ResourcePasses(optional_tuning_reserve_bytes=134217728,fitting_subtile_nodes=16384),),max_candidates=1)
        strategy=fitting_liveness_strategy(fused_spectrum_strategy(padded_fft_strategy(seeds[0])))
        if option.inverse=='arena':strategy=inverse_arena_strategy(strategy)
        if option.metadata=='miller-retirement':
            strategy=(miller_inverse_arena_strategy(strategy) if option.inverse=='arena' else miller_liveness_strategy(strategy))
        elif option.metadata=='phase-regeneration':strategy=reciprocal_phase_strategy(strategy)
        # Schedule names alone are insufficient: retain a distinct structural
        # option identity even when two composition helpers share a base name.
        strategy.name+='-pme-'+key[:16]
        strategy.source_sha256['src/erstream/backends/dpa4c/lr_pme_resource_catalog.py']=sha(base_strategy.lowering.source_root/'src/erstream/backends/dpa4c/lr_pme_resource_catalog.py')
        strategies.append(strategy)
    return strategies,dict(generated=[dict(name=s.name,implementation=s.recipe,output=str(s.lowering.output),lifetime_plan=asdict(p)) for s,p in zip(strategies,options)],
        scope='Bounded model-structural PME lifetime candidates; no automatic enablement, extrapolated costs or capacity admission')
