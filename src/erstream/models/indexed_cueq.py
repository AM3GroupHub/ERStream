# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Per-signature indexed TP operand lowering, preserving native TP arithmetic.

ChannelWiseTensorProduct forwards indices_1 as input_indices[1] (operand 0
is weights), indices_out as output_indices[0], size_out as output_shapes[0].
The reference backend is explicit CPU bookkeeping validation, never fallback.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import types

import torch


# Only the graph scheduler may establish this scope after preparing indices.
_prepared = ContextVar('erstream_prepared_indices', default=False)


@contextmanager
def prepared_indices():
    """Internal: pad_graph indices derived from a validated candidate topology."""
    token = _prepared.set(True)
    try:
        yield
    finally:
        _prepared.reset(token)


def _channel_wise_indexed(tp, x1, x2, weight, indices_1, indices_out, size_out):
    """cuEquivariance ChannelWiseTensorProduct.forward with a device-resident output-shape hint.

    cuequivariance_torch 0.12 builds the shape hint as torch.empty(size_out, 1).to(device), a
    host-to-device copy on every call that blocks CUDA-graph capture. The arithmetic below is
    the library's own forward (transpose_in1/2, f, transpose_out); only the hint is allocated
    on the device. Other modules (e.g. the CPU reference) use their own forward unchanged.
    """
    if not all(hasattr(tp, name) for name in ('f', 'transpose_in1', 'transpose_in2', 'transpose_out')):
        return tp(x1, x2, weight, indices_1=indices_1, indices_out=indices_out, size_out=size_out)
    if getattr(tp, 'weight', None) is not None:
        raise ValueError('indexed: internal-weight ChannelWiseTensorProduct is not supported')
    x1 = tp.transpose_in1(x1)
    x2 = tp.transpose_in2(x2)
    hint = torch.empty(size_out, 1, device=x1.device)
    output = tp.f([weight, x1, x2], input_indices={1: indices_1},
                  output_shapes={0: hint}, output_indices={0: indices_out})
    return tp.transpose_out(output[0])


def residual_receivers(block, sender_feats, receiver_feats, receiver_attrs,
                       senders, receivers, edge_attrs, edge_feats, cutoff):
    sc = block.skip_tp(receiver_feats, receiver_attrs)
    lifted = block.linear_up(sender_feats)
    lifted = torch.nn.functional.pad(lifted, (0, 0, 0, (1 << (lifted.shape[0]-1).bit_length())-lifted.shape[0]))
    weights = block.conv_tp_weights(edge_feats)
    if cutoff is not None:
        weights = weights * cutoff
    summed = _channel_wise_indexed(block.conv_tp, lifted, edge_attrs, weights, senders,
                                   receivers, receiver_attrs.shape[0])
    result = block.linear(summed) / block.avg_num_neighbors
    return block.reshape(result), sc


class TorchIndexedReference(torch.nn.Module):
    """Explicit gather/native TP/index_add reference; not a performance path."""
    def __init__(self, exact):
        super().__init__()
        self.exact = exact

    def forward(self, x, angular, weights, *, indices_1, indices_out, size_out):
        messages = self.exact(x[indices_1], angular, weights)
        return messages.new_zeros((size_out, messages.shape[-1])).index_add(0, indices_out, messages)


def validate_indexed(model, config):
    from mace.modules.blocks import RealAgnosticResidualInteractionBlock
    if set(config) - {'signature', 'backend'}:
        raise ValueError('indexed: unknown option')
    backend = config.get('backend', 'cueq')
    if backend not in ('cueq', 'torch_reference'):
        raise ValueError('indexed: backend must be cueq or torch_reference')
    if any(type(b) is not RealAgnosticResidualInteractionBlock for b in model.interactions):
        raise ValueError('indexed: RealAgnosticResidualInteractionBlock required')
    if any(hasattr(b, 'conv_fusion') or 'forward' in b.__dict__ for b in model.interactions):
        raise ValueError('indexed: unfused, unmodified interaction forward required')
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError('indexed: frozen parameters required')
    if backend == 'cueq':
        try:
            from importlib.metadata import version
            if version('cuequivariance-torch') != '0.12.0':
                raise ValueError('indexed: cuequivariance-torch 0.12.0 required')
            from cuequivariance_torch import ChannelWiseTensorProduct
            from cuequivariance_torch.primitives.segmented_polynomial_uniform_1d import SegmentedPolynomialFromUniform1dJit
        except ImportError as exc:
            raise ValueError('indexed: cuEquivariance 0.12.0 dependency required') from exc
        if any(type(b.conv_tp) is not ChannelWiseTensorProduct for b in model.interactions):
            raise ValueError('indexed: native cuEquivariance ChannelWiseTensorProduct required')
        if any(b.conv_tp.method != 'uniform_1d' or type(b.conv_tp.f.m) is not SegmentedPolynomialFromUniform1dJit
               for b in model.interactions):
            raise ValueError('indexed: uniform_1d native indexed operand support required')
        if next(model.parameters()).device.type != 'cuda':
            raise ValueError('indexed: cueq backend requires CUDA model')
    elif next(model.parameters()).device.type != 'cpu':
        raise ValueError('indexed: torch_reference requires CPU model')


def _state_stamp(block):
    return tuple((id(t), t._version, t.data_ptr(), t.dtype, t.device, tuple(t.shape))
                 for t in (*block.parameters(), *block.buffers()))


def _forward(self, node_attrs, node_feats, edge_attrs, edge_feats, edge_index,
             cutoff=None, lammps_class=None, lammps_natoms=(0, 0), first_layer=False):
    if lammps_class is not None or lammps_natoms != (0, 0):
        raise ValueError('indexed: LAMMPS/ghost exchange unsupported')
    if any(p.requires_grad for p in self.parameters()):
        raise ValueError('indexed: frozen parameters required at execution')
    if _state_stamp(self) != self._indexed_stamp:
        raise ValueError('indexed: frozen interaction state changed; reload checkpoint')
    if self.training:
        raise ValueError('indexed: eval mode required')
    if node_feats.shape[0] < 1 or node_feats.shape[0] != node_attrs.shape[0]:
        raise ValueError('indexed: nonempty equal sender/receiver node extent required')
    if edge_index.dtype != torch.int64 or edge_index.shape != (2, len(edge_attrs)):
        raise ValueError('indexed: int64 (2,E) edge_index required')
    if not _prepared.get() and bool(((edge_index < 0) | (edge_index >= len(node_feats))).any()):
        raise ValueError('indexed: edge index outside node extent')
    return residual_receivers(self, node_feats, node_feats, node_attrs,
                              edge_index[0], edge_index[1], edge_attrs, edge_feats, cutoff)


def install_indexed(model, config):
    backend = config.get('backend', 'cueq')
    for block in model.interactions:
        if backend == 'torch_reference':
            block.conv_tp = TorchIndexedReference(block.conv_tp)
        block._indexed_stamp = _state_stamp(block)
        block.forward = types.MethodType(_forward, block)
    return dict(signature=config['signature'], backend=backend, input_padding='next_power_of_two', gpu_qualified=False)
