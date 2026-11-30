# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""One-hop Z*(pair) method: PAIR half-scatter, restricted to receiver-local raw charges.

Vectors use sender minus receiver INCLUDING lattice images. No projection
occurs inside the response: projected physical charges supply only q*I.
"""
import torch


def local_pair_response(owned_raw_charge, edge_vectors, edge_index, physical_ids,
                        n_atoms, *, num_interactions, locality_verified=False,
                        retain_graph=True, out=None, segment_plans=None):
    """Accumulate one owned-output tile without an N-by-N Jacobian.

    Owned outputs occupy patch prefix [0,M); every edge must end there.
    Caller must independently establish geometric receiver locality; interaction
    count alone cannot prove it. Input vectors are the original differentiable
    FP64 engine buffer, even if the backbone internally casts to FP32.
    ``out`` is a private detached FP64 global response buffer; image nodes map
    through physical_ids only AFTER their explicit-image outer product.
    """
    if type(num_interactions) is not int or num_interactions != 1:
        raise ValueError('PAIR sum-VJP requires exactly one interaction; MP rejected')
    if locality_verified is not True:
        raise ValueError('Independently verified receiver locality is required')
    if type(n_atoms) is not int or n_atoms < 1:
        raise ValueError('n_atoms must be positive')
    if edge_vectors.ndim != 2 or edge_vectors.shape[1] != 3 or edge_vectors.dtype != torch.float64 or not edge_vectors.requires_grad:
        raise ValueError('Require differentiable original FP64 (E,3) vectors')
    if owned_raw_charge.ndim != 1 or owned_raw_charge.dtype != torch.float64 or not owned_raw_charge.requires_grad:
        raise ValueError('Require differentiable raw FP64 owned charges')
    m = owned_raw_charge.numel()
    if physical_ids.ndim != 1 or physical_ids.dtype != torch.int64 or not 0 < m <= physical_ids.numel():
        raise ValueError('Invalid physical IDs or owned prefix')
    if edge_index.dtype != torch.int64 or edge_index.shape != (2, len(edge_vectors)):
        raise ValueError('edge_index must be int64 (2,E)')
    if any(t.device != edge_vectors.device for t in (owned_raw_charge, edge_index, physical_ids)):
        raise ValueError('All tensors must share device')
    if bool(((physical_ids < 0) | (physical_ids >= n_atoms)).any()) or physical_ids[:m].unique().numel() != m:
        raise ValueError('Invalid or duplicate physical owners')
    if bool((edge_index < 0).any()) or bool((edge_index[0] >= len(physical_ids)).any()) or bool((edge_index[1] >= m).any()):
        raise ValueError('Every edge must have an owned receiver and valid sender')
    if out is None:
        out = torch.zeros((n_atoms, 3, 3), dtype=torch.float64, device=edge_vectors.device)
    if out.shape != (n_atoms, 3, 3) or out.dtype != torch.float64 or out.device != edge_vectors.device or out.requires_grad:
        raise ValueError('out must be detached FP64 global response')
    return prepared_response(owned_raw_charge, edge_vectors, edge_index, physical_ids, n_atoms,
                             retain_graph=retain_graph, out=out, segment_plans=segment_plans)


def prepared_response(owned_raw_charge, edge_vectors, edge_index, physical_ids,
                      n_atoms, *, retain_graph=True, out=None, segment_plans=None):
    """Internal sync-free arithmetic; caller must hold a checked topology token.

    Cutoff filtering may only remove candidate edges, preserving their order.
    The graph scheduler may supply inert padded edges and masked owner charges;
    its padded node IDs then include dummy nodes that are discarded on unpack.
    Do not call with arbitrary indices.
    """
    # Metadata checks remain cheap and capture-safe; value checks belong to
    # ValidatedTopology. Preserve the standalone response's dtype/AD contract.
    if (edge_vectors.ndim != 2 or edge_vectors.shape[1] != 3
            or edge_vectors.dtype != torch.float64 or not edge_vectors.requires_grad):
        raise ValueError('Require differentiable original FP64 (E,3) vectors')
    if (owned_raw_charge.ndim != 1 or owned_raw_charge.dtype != torch.float64
            or not owned_raw_charge.requires_grad):
        raise ValueError('Require differentiable raw FP64 owned charges')
    if (physical_ids.ndim != 1 or physical_ids.dtype != torch.int64
            or not 0 < owned_raw_charge.numel() <= physical_ids.numel()):
        raise ValueError('Invalid physical IDs or owned prefix')
    if edge_index.dtype != torch.int64 or edge_index.shape != (2, len(edge_vectors)):
        raise ValueError('edge_index must be int64 (2,E)')
    if any(t.device != edge_vectors.device for t in (owned_raw_charge, edge_index, physical_ids)):
        raise ValueError('All tensors must share device')
    if type(n_atoms) is not int or n_atoms < 1:
        raise ValueError('n_atoms must be positive')
    if out is None:
        out = torch.zeros((n_atoms, 3, 3), dtype=torch.float64, device=edge_vectors.device)
    if (out.shape != (n_atoms, 3, 3) or out.dtype != torch.float64
            or out.device != edge_vectors.device or out.requires_grad):
        raise ValueError('out must be detached FP64 global response')
    g, = torch.autograd.grad(owned_raw_charge.sum(), edge_vectors, retain_graph=retain_graph)
    outer = 0.5 * edge_vectors.detach()[:, :, None] * g.detach()[:, None, :]
    if segment_plans is None:
        out.index_add_(0, physical_ids[edge_index[1]], outer)
        out.index_add_(0, physical_ids[edge_index[0]], -outer)
    else:
        from .segment_sum import segment_add_
        segment_add_(out, outer.contiguous(), segment_plans[0])
        segment_add_(out, (-outer).contiguous(), segment_plans[1])
    return out


def tile_pair(tileset, tile, q, x, vec, positions):
    """Adapt the one-hop half-scatter to the multi-hop path's T/U interface.

    Return twice the combined response as T, with zero U; assembly halves it.
    Original unpadded vectors retain their path through padding into the model.
    """
    tileset._pair_topologies[id(tile)].check(tile, tileset.hops)
    plans = None
    if tileset.segment_sum:
        s, d, _, keep = tileset._edges(tile, positions, return_keep=True)
        from .segment_sum import filter_segments
        metadata = tileset._step_metadata.setdefault(id(tile), {})
        if 'first_order_segments' not in metadata:
            metadata['first_order_segments'] = (
                filter_segments(tile.segment_receivers, keep), filter_segments(tile.segment_senders, keep))
        plans = metadata['first_order_segments']
    else:
        s, d, _ = tileset._edges(tile, positions)
    response = prepared_response(
        q, vec, torch.stack((s, d)), torch.arange(len(x), device=x.device), len(x),
        segment_plans=plans)
    return response * 2, q.new_zeros(len(q), 3, 3)


def _stamp(tensor):
    return None if tensor is None else (id(tensor), tensor.data_ptr(), tensor._version,
                                       tuple(tensor.shape), tensor.dtype, tensor.device)


class ValidatedTopology:
    """Rebuild-time proof for receiver locality and candidate index bounds.

    Tensor identities/storage/versions and Python depth are checked without
    device reads. Mutation invalidates the proof, including periodic images.
    Derived cutoff subsets and pad_graph's dummy-only remapping preserve it.
    """
    def __init__(self, tile, n_atoms, hops):
        if hops != 1:
            raise ValueError('one_hop requires receptive_hops == 1 and tile hops == 1')
        ids, s, d, m = tile.A, tile.s, tile.d, tile.nown
        if ids.dtype != torch.int64 or ids.ndim != 1 or not 0 < m <= len(ids):
            raise ValueError('Invalid physical IDs or owned prefix')
        if type(n_atoms) is not int or n_atoms < 1:
            raise ValueError('n_atoms must be positive')
        if any(x.dtype not in (torch.int32, torch.int64) or x.ndim != 1 or x.device != ids.device
               for x in (s, d)) or len(s) != len(d):
            raise ValueError('Invalid candidate edge arrays')
        if bool(((ids < 0) | (ids >= n_atoms)).any()) or ids[:m].unique().numel() != m:
            raise ValueError('Invalid or duplicate physical owners')
        if bool(((s < 0) | (s >= len(ids)) | (d < 0) | (d >= m)).any()):
            raise ValueError('Every edge must have an owned receiver and valid sender')
        self.signature = self._signature(tile, hops)

    @staticmethod
    def _signature(tile, hops):
        return (id(tile), hops, tuple(tile.depth),
                tuple(_stamp(x) for x in (tile.A, tile.s, tile.d, tile.I, tile.img)))

    def check(self, tile, hops):
        if self._signature(tile, hops) != self.signature:
            raise RuntimeError('one_hop: validated topology changed; rebuild required')


def select_schedule(schedule, engine):
    """Validate a request against ``engine``'s architecture; return the canonical method.

    'auto' resolves to the architecture's method (``method.architecture``).
    """
    from .method import require
    return require(schedule, engine)
