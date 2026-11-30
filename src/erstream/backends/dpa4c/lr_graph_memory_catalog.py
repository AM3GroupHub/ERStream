# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Bounded compiler memory-policy menu over a guarded periodic base strategy.

Material names do not participate. Candidate generation and backend registration
do not admit costs; the measured-plan cache retains that responsibility.
"""
from .lr_periodic_packet_backend import PeriodicPacketCudaInferenceLowering, SCHEDULE
from .lr_graph_capacity_backend import capacity_guard_strategy
from .lr_edge_slack_backend import edge_slack_strategy
from .lr_prefix_mask_backend import prefix_mask_strategy
from .lr_spatial_backend import sha

SOURCE = 'src/erstream/backends/dpa4c/lr_graph_memory_catalog.py'
POLICIES = ('base', 'one-percent', 'implicit-prefix')


def generate_graph_memory_strategies(base_strategy, *, policies=POLICIES, max_candidates=3):
    """Generate only a finite structural menu; never estimate or invent costs."""
    if type(max_candidates) is not int or max_candidates < 1:
        raise ValueError('positive graph-memory candidate budget required')
    policies = tuple(policies)
    if not policies or len(set(policies)) != len(policies):
        raise ValueError('nonempty unique memory policies required')
    if any(policy not in POLICIES for policy in policies):
        raise ValueError('unsupported graph-memory policy')
    if len(policies) > max_candidates:
        raise ValueError('graph-memory candidate budget exceeded')
    base = base_strategy.lowering
    if type(base) is not PeriodicPacketCudaInferenceLowering:
        raise ValueError('matching public periodic base required')
    if base_strategy.recipe.get('execution_schedule') != SCHEDULE:
        raise ValueError('matching periodic schedule required')
    generated, rejected = [], []
    for policy in policies:
        if policy == 'base':
            generated.append(base_strategy)
            continue
        slack = edge_slack_strategy(capacity_guard_strategy(base_strategy))
        reason = slack.lowering._slack_guard(slack.recipe)
        if reason:
            rejected.append(dict(policy=policy, reason=reason))
            continue
        candidate = slack
        if policy == 'implicit-prefix':
            candidate = prefix_mask_strategy(slack)
            reason = candidate.lowering._prefix_guard(candidate.recipe)
            if reason:
                rejected.append(dict(policy=policy, reason=reason))
                continue
        candidate.source_sha256[SOURCE] = sha(base.source_root / SOURCE)
        generated.append(candidate)
    return generated, dict(generated=[dict(name=s.name, implementation=s.recipe)
                                     for s in generated], rejected=rejected,
        max_candidates=max_candidates, scope='Bounded structural compiler memory menu. '
        'Fidelity, actual graph sizing, independent complete-step costs and capacity '
        'are separate gates. No material dispatch, estimated cost admission, '
        'automatic production enablement or universal qualification.')


def register_graph_memory_strategies(registry, strategies):
    """Connect generated recipes to the existing source-verified backend router.

    Validate uniqueness before registering, to avoid partially registering a
    duplicated menu. Unknown measured costs still use ordinary reference fallback.
    """
    strategies = tuple(strategies)
    keys = [(s.lowering.identity, s.recipe['execution_schedule']) for s in strategies]
    if len(set(keys)) != len(keys):
        raise ValueError('duplicate graph-memory library/schedule')
    for strategy in strategies:
        registry.register(strategy.lowering, schedule=strategy.recipe['execution_schedule'])
