# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Reject unsupported INT32 edge capacity before allocation or kernel launch."""
from contextlib import contextmanager
import hashlib


def lower(source):
    signature = '    def _allocate_edges(self, capacity: int) -> None:\n'
    if source.count(signature) != 1:
        raise ValueError('unique edge allocator required for capacity guard')
    guard = ('        if int(capacity) >= 2**31:\n'
             '            from erstream.backends.dpa4c.lr_inference_executor import UnsupportedPlan\n'
             '            raise UnsupportedPlan("INT32 query capacity must be below 2**31 edge slots")\n')
    return source.replace(signature, signature + guard)


@contextmanager
def graph_capacity_guard():
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_direct_csr as direct
    original = direct.lower_producer
    record = dict(programs=[], edge_slot_limit_exclusive=2**31,
                  contract='Guard executes before edge allocator body; query math, buffers '
                           'and all supported capacities are unchanged.')

    def producer(source):
        generated = lower(original(source))
        record['programs'].append(hashlib.sha256(generated.encode()).hexdigest())
        return generated

    direct.lower_producer = producer
    try:
        yield record
    finally:
        direct.lower_producer = original
