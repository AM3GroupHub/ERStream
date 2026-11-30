# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Private canonical CSR prefix representation; no retained edge-mask array."""
from contextlib import contextmanager
import hashlib


def lower(source):
    allocation = 'self.edge_mask = torch.zeros(cap, dtype=torch.bool, device=dev)'
    update = '        update_prefix_mask(self.edge_mask, self.destination_row_ptr)'
    if source.count(allocation) != 1 or source.count(update) != 1:
        raise ValueError('unique canonical prefix allocation/update required')
    if 'destination_sorted=True' not in source or 'torch.cumsum(self._counts' not in source:
        raise ValueError('canonical destination CSR producer required')
    source = source.replace(allocation, 'self.edge_mask = torch.empty(0, dtype=torch.bool, device=dev)')
    return source.replace(update, '        # Native canonical readers are bounded by CSR; mask pointer is null.')


@contextmanager
def implicit_prefix_mask():
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_graph_layout as layout
    from erstream.backends.dpa4c.runtime_ops import sto_minimal_graph as minimal
    original = layout.canonical_identity_elision
    record = dict(programs=[], removed_bytes_per_edge_slot=1,
                  contract='Private canonical destination CSR, empty contiguous bool marker. '
                  'Every visited edge precedes the CSR terminal offset; nullable native '
                  'mask readers therefore preserve the all-true visited prefix. '
                  'Unsupported generic graph consumers remain outside this strategy.')

    @contextmanager
    def context():
        with original() as state:
            previous = minimal.narrow_edge_indices

            def producer(source):
                result = lower(previous(source))
                record['programs'].append(hashlib.sha256(result.encode()).hexdigest())
                return result

            minimal.narrow_edge_indices = producer
            try:
                yield state
            finally:
                minimal.narrow_edge_indices = previous

    layout.canonical_identity_elision = context
    try:
        yield record
    finally:
        layout.canonical_identity_elision = original
