# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Signature-admitted message reduction without modifying upstream MACE globals.

Interaction recomposition follows the indexed kernel, with an explicit
edge-output TP followed by CSR reduction even when indexed operands are enabled.
"""
import contextlib
import contextvars
import types

import torch

from erstream.core.pair.segment_sum import prepare_segments, segment_sum

_CACHE = contextvars.ContextVar('segment_sum_active_topology', default=None)


@contextlib.contextmanager
def active_topology(metadata):
    token = _CACHE.set(metadata.setdefault('segment_plans', {}))
    try:
        yield
    finally:
        _CACHE.reset(token)


def receiver_plan(receivers, rows):
    cache = _CACHE.get()
    key = (rows, len(receivers))
    if cache is None:
        return prepare_segments(receivers.contiguous(), rows)
    if key not in cache:
        cache[key] = prepare_segments(receivers.contiguous(), rows)
    return cache[key]


def validate_segment(model, config):
    from mace.modules.blocks import RealAgnosticResidualInteractionBlock
    if set(config) - {'signature', 'backend', 'accumulation'}:
        raise ValueError('segment_sum: unknown option')
    backend = config.get('backend', 'triton')
    if backend not in ('triton', 'torch_reference'):
        raise ValueError('segment_sum: backend must be triton or torch_reference')
    expected = 'cuda' if backend == 'triton' else 'cpu'
    if next(model.parameters()).device.type != expected:
        raise ValueError(f'segment_sum: {backend} requires {expected} model')
    if config.get('accumulation', 'native') not in ('native', 'fp64'):
        raise ValueError('segment_sum: accumulation must be native or fp64')
    if any(type(b) is not RealAgnosticResidualInteractionBlock or hasattr(b, 'conv_fusion')
           or 'forward' in b.__dict__ for b in model.interactions):
        raise ValueError('segment_sum: unmodified unfused RealAgnosticResidualInteractionBlock required')
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError('segment_sum: frozen eval model required')


def _forward(self, node_attrs, node_feats, edge_attrs, edge_feats, edge_index,
             cutoff=None, lammps_class=None, lammps_natoms=(0, 0), first_layer=False):
    from .indexed_cueq import _state_stamp
    if self.training or any(p.requires_grad for p in self.parameters()):
        raise ValueError('segment_sum: frozen eval interaction required')
    if _state_stamp(self) != self._segment_stamp:
        raise ValueError('segment_sum: frozen interaction state changed')
    if lammps_class is not None or lammps_natoms != (0, 0):
        raise ValueError('segment_sum: LAMMPS/ghost exchange unsupported')
    if edge_index.dtype != torch.int64 or edge_index.shape != (2, len(edge_attrs)):
        raise ValueError('segment_sum: int64 (2,E) edge_index required')
    if node_feats.ndim != 2 or len(node_feats) != len(node_attrs) or not len(node_feats):
        raise ValueError('segment_sum: nonempty equal node feature/attribute extent required')
    s, d = edge_index
    plan = receiver_plan(d, len(node_feats))
    if bool(((s < 0) | (s >= len(node_feats))).any()):
        raise ValueError('segment_sum: sender outside node extent')
    sc = self.skip_tp(node_feats, node_attrs)
    lifted = self.linear_up(node_feats)
    weights = self.conv_tp_weights(edge_feats)
    if cutoff is not None:
        weights = weights * cutoff
    if self._segment_indexed:
        # Identity edge destinations preserve indexed sender lowering while
        # preventing the TP from aggregating receiver messages internally.
        lifted = torch.nn.functional.pad(lifted, (0, 0, 0, (1 << (len(lifted)-1).bit_length())-len(lifted)))
        messages = self.conv_tp(lifted, edge_attrs, weights, indices_1=s,
                               indices_out=torch.arange(len(s), device=s.device), size_out=len(s))
    else:
        messages = self.conv_tp(lifted[s], edge_attrs, weights)
    dtype = torch.float64 if self._segment_accumulation == 'fp64' else messages.dtype
    summed = segment_sum(messages.contiguous(), plan, dtype=dtype).to(messages.dtype)
    result = self.linear(summed) / self.avg_num_neighbors
    return self.reshape(result), sc


def install_segment(model, config, *, indexed=False):
    from .indexed_cueq import _state_stamp
    for block in model.interactions:
        block._segment_indexed = indexed
        block._segment_accumulation = config.get('accumulation', 'native')
        block._segment_stamp = _state_stamp(block)
        block.forward = types.MethodType(_forward, block)
    model._segment_config = dict(config)
    return dict(signature=config['signature'], backend=config.get('backend', 'triton'),
                accumulation=config.get('accumulation', 'native'), gpu_qualified=False,
                indexed_edge_outputs=indexed)
