# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Layer-aware MACE forward for tiles: interaction layer i only processes edges whose receiver needs layer-i
features (layer 0: owners + one hop; layer 1: owners). Exact for the owner outputs; arithmetic per edge unchanged.
Installed by patching mace_er.model.graph.short_range_block; inactive (stock path) unless CTX is set."""
import threading

import torch
import mace_er.model.graph as G
from mace_er.model.locality import block_flag

_ORIG = G.short_range_block
CTX = threading.local()   # per-thread: CTX.layer_edges (multi-GPU workers run in separate threads)


def _take(x, idx):
    return x if (idx is None or x is None) else x.index_select(0, idx)


def layered_block(model, node_attrs, edge_index, vectors, lengths, node_heads, num_atoms_arange,
                  batch=None, embedding_inputs=None):
    layer_edges = getattr(CTX, 'layer_edges', None)
    if layer_edges is None or hasattr(model, 'joint_embedding'):
        return _ORIG(model, node_attrs, edge_index, vectors, lengths, node_heads, num_atoms_arange, batch, embedding_inputs)
    node_e0 = model.atomic_energies_fn(node_attrs)[num_atoms_arange, node_heads]
    node_feats = model.node_embedding(node_attrs)
    edge_attrs = model.spherical_harmonics(vectors)
    edge_feats, cutoff = model.radial_embedding(lengths, node_attrs, edge_index, model.atomic_numbers)
    if hasattr(model, 'pair_repulsion'):
        pair_node_energy = model.pair_repulsion_fn(lengths, node_attrs, edge_index, model.atomic_numbers)
    else:
        pair_node_energy = torch.zeros_like(node_e0)
    node_es_list = [pair_node_energy]
    node_feats_list = []
    envelope = None
    if any(block_flag(block, 'takes_envelope') for block in model.interactions):
        envelope = cutoff if cutoff is not None else model.radial_embedding.cutoff_fn(lengths)
    for i, (interaction, product) in enumerate(zip(model.interactions, model.products, strict=True)):
        idx = layer_edges[i]
        extra = {'envelope': _take(envelope, idx)} if block_flag(interaction, 'takes_envelope') else {}
        node_feats, sc = interaction(node_attrs=node_attrs, node_feats=node_feats,
                                     edge_attrs=_take(edge_attrs, idx), edge_feats=_take(edge_feats, idx),
                                     edge_index=edge_index if idx is None else edge_index.index_select(1, idx),
                                     cutoff=_take(cutoff, idx), first_layer=(i == 0), lammps_class=None,
                                     lammps_natoms=(0, 0), **extra)
        node_feats = product(node_feats=node_feats, sc=sc, node_attrs=node_attrs)
        node_feats_list.append(node_feats)
    for i, readout in enumerate(model.readouts):
        feat_idx = -1 if len(model.readouts) == 1 else i
        node_es_list.append(readout(node_feats_list[feat_idx], node_heads)[num_atoms_arange, node_heads])
    node_inter_es = torch.sum(torch.stack(node_es_list, dim=0), dim=0)
    node_inter_es = model.scale_shift(node_inter_es, node_heads)
    return {'node_e0': node_e0, 'node_inter_es': node_inter_es, 'node_feats_list': node_feats_list,
            'embedding_node_energy': None}


G.short_range_block = layered_block
