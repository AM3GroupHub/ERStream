# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Reduce initial edge slack without dropping edges or weakening growth checks."""
from contextlib import contextmanager
import hashlib


def lower_source(source, percent=5):
    if percent != 5:
        raise ValueError('unqualified initial edge reserve')
    old='self._allocate_edges(_round_up(1.15 * n_edges, 64, 64) + 2)'
    if source.count(old)!=1:
        raise ValueError('initial edge-sizing contract changed')
    if 'self._allocate_edges(_round_up(1.25 * self.capacity, 64, 64))' not in source:
        raise ValueError('guarded edge-growth contract changed')
    if 'count_only=False' not in source or '(self.num_neighbors != self._counts).any()' not in source:
        raise ValueError('direct CSR count/fill validation required')
    return source.replace(old,'self._allocate_edges(_round_up(1.05 * n_edges, 64, 64) + 2)')


@contextmanager
def edge_reserve(percent=5):
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_direct_csr as parent
    if percent != 5:raise ValueError('unqualified initial edge reserve')
    previous=parent.lower_producer
    record=dict(initial_reserve_percent=percent,growth_factor=1.25,guard_edges=2,generated=[],
                contract='Allocation slack only; every counted edge is filled; unchanged overflow/growth and graph consumers')
    def lower(source):
        base=previous(source);lowered=lower_source(base,percent)
        record['generated'].append(dict(parent_sha256=hashlib.sha256(base.encode()).hexdigest(),
                                       lowered_sha256=hashlib.sha256(lowered.encode()).hexdigest()))
        return lowered
    parent.lower_producer=lower
    try:yield record
    finally:parent.lower_producer=previous
