# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Explicit 1% allocation policy over the qualified 5% producer pass."""
from contextlib import contextmanager
import hashlib


def lower(source):
    old = 'self._allocate_edges(_round_up(1.05 * n_edges, 64, 64) + 2)'
    if source.count(old) != 1:
        raise ValueError('qualified 5% sizing expression required')
    if 'self._allocate_edges(_round_up(1.25 * self.capacity, 64, 64))' not in source:
        raise ValueError('unchanged overflow growth required')
    if '(self.num_neighbors != self._counts).any()' not in source:
        raise ValueError('count/fill agreement guard required')
    return source.replace(old, 'self._allocate_edges(_round_up(1.01 * n_edges, 64, 64) + 2)')


@contextmanager
def one_percent_edge_slack():
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_edge_reserve as reserve
    previous_lower, previous_context = reserve.lower_source, reserve.edge_reserve
    record = dict(initial_reserve_percent=1, guard_edges=2, growth_factor=1.25,
                  generated=[], contract='Allocation slack only; all counted edges retained. '
                  'Count/fill agreement, overflow growth and representation checks unchanged.')

    def transform(source, percent=5):
        base = previous_lower(source, percent)
        result = lower(base)
        record['generated'].append(dict(parent_sha256=hashlib.sha256(base.encode()).hexdigest(),
                                       lowered_sha256=hashlib.sha256(result.encode()).hexdigest()))
        return result

    @contextmanager
    def context(percent=5):
        with previous_context(percent) as state:
            state['requested_initial_reserve_percent'] = state['initial_reserve_percent']
            state['initial_reserve_percent'] = 1
            yield state

    reserve.lower_source, reserve.edge_reserve = transform, context
    try:
        yield record
    finally:
        reserve.lower_source, reserve.edge_reserve = previous_lower, previous_context
