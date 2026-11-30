# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Tile-local segment_sum dispatch; defaults retain the existing eager path."""
import torch

from .segment_sum import prepare_segments, segment_add_


def configure_tiles(ts):
    model = getattr(ts.eng, 'model', None)
    ts.segment_sum = bool(getattr(model, '_segment_config', None))
    if ts.segment_sum and ts.cuda_graphs:
        raise ValueError('segment_sum: cuda_graphs unsupported; active topology validation requires eager execution')


def prepare_tiles(ts, rows):
    if not ts.segment_sum:
        return
    for tile in ts.tiles:
        # Physical IDs can repeat in image tiles; group explicitly once/rebuild.
        tile.segment_nodes = prepare_segments(tile.A, rows, group_physical=True, dense=False)
        tile.segment_receivers = prepare_segments(tile.d.to(torch.int64), len(tile.A), dense=False)
        if ts.pair_schedule == 'one_hop':
            tile.segment_senders = prepare_segments(tile.s.to(torch.int64), len(tile.A),
                                                     group_physical=True, dense=False)


def forward(ts, nt, s, d, vec, depth, metadata):
    from erstream.models.segment_sum import active_topology
    receivers = metadata.setdefault('segment_receivers', d.detach())
    if not torch.equal(receivers, d):
        raise ValueError('segment_sum: active receiver topology changed within step')
    with active_topology(metadata):
        return ts.fwd(nt, s, d, vec, depth, n_e=metadata.get('prune_edges'))


def add_tile(ts, output, values, tile):
    if ts.segment_sum:
        return segment_add_(output, values.detach().contiguous(), tile.segment_nodes)
    return output.index_add_(0, tile.A, values)
