# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Public semantic contract for explicitly qualified native strategy selection.

This identity permits cost comparison across matching native libraries. It is
not a fidelity certificate: cache admission still requires reference gates,
independent measurements and each implementation's actual source identities.
"""
import hashlib
import json


_SCOPE = 'C32/L2 no-spin two independent VJPs sharing edge geometry and radial interpolation'
_CONTRACT = dict(
    schema=1, name='frozen-dpa4c-lr-bec', descriptor_channels=32, lmax=2,
    spin=False, outputs=['energy','force','stress','charge','bec'],
    graph='canonical-int32-destination', model_precision='float32',
    fitting='readonly-compensated-tf32x3', charge_math='highest-float32',
    final_accumulation='float64', scheduling='single-stream',
    physics='checkpoint-and-native-pme-unchanged',
    ownership='caller-owned-observables;invocation-owned-scratch',
    state='matching-retained-or-tiled-recomputed-producer-consumer',
    radial='matching-factorized-or-folded-fixed-coefficient-interpolation',
)


def dpa4c_bec_family_sha256(build):
    """Fail closed on native ABIs outside the measured structural family."""
    if build.get('status') != 'built' or build.get('scope') != _SCOPE:
        raise ValueError('unsupported native semantic family')
    for name in ('energy_seed','separate_cotangents','weighted_cotangent',
                 'stream_bec','stream_force_virial'):
        if build.get(name) is not True:
            raise ValueError('unsupported native semantic contract: '+name)
    if build.get('bec_local_precision') != 'float64' or build.get('bec_reduction') != 'destination':
        raise ValueError('unsupported native BEC reduction contract')
    for name in ('recompute_state','folded_pair_tables'):
        if name in build and not isinstance(build[name],bool):
            raise ValueError('invalid native strategy representation: '+name)
    return hashlib.sha256(json.dumps(_CONTRACT,sort_keys=True,separators=(',',':')).encode()).hexdigest()
