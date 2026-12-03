# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Elide identity order only for the retained canonical, destination-CSR producer."""
from contextlib import contextmanager
import torch
import triton
import triton.language as tl


@triton.jit
def _prefix_mask(MASK, LAST, N:tl.constexpr, BLOCK:tl.constexpr):
    index=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    end=tl.load(LAST)
    tl.store(MASK+index,index<end,index<N)


def update_prefix_mask(mask,row_pointer):
    if mask.dtype!=torch.bool or row_pointer.dtype!=torch.int64 or not mask.is_contiguous():
        raise ValueError('requires contiguous bool mask and int64 CSR offsets')
    _prefix_mask[(triton.cdiv(mask.numel(),4096),)](mask,row_pointer[-1:],mask.numel(),4096)


@contextmanager
def canonical_identity_elision():
    from erstream.backends.dpa4c.runtime_ops import sto_minimal_graph
    original=sto_minimal_graph.narrow_edge_indices
    record=dict(calls=0,contract='canonical destination CSR, int32 indices, inference-only graph',
                savings='4 bytes per edge slot; remove identity permutation, preserve prefix mask',
                mask_updates='GPU-only; unchanged CSR terminal offset')
    def lower(source):
        source=original(source)
        edits={
            'self.destination_order = torch.arange(cap, dtype=torch.int32, device=dev)':
                'self.destination_order = torch.empty(0, dtype=torch.int32, device=dev)',
            '        torch.lt(\n            self.destination_order, self.destination_row_ptr[-1], out=self.edge_mask\n        )':
                '        from erstream.backends.dpa4c.runtime_ops.dpa4clr_graph_layout import update_prefix_mask\n'
                '        update_prefix_mask(self.edge_mask, self.destination_row_ptr)',
        }
        for old,new in edits.items():
            if source.count(old)!=1:raise ValueError('unsupported graph producer source contract: '+old)
            source=source.replace(old,new)
        if 'destination_sorted=True' not in source:raise ValueError('canonical graph contract missing')
        record['calls']+=1
        return source
    sto_minimal_graph.narrow_edge_indices=lower
    try:yield record
    finally:sto_minimal_graph.narrow_edge_indices=original
