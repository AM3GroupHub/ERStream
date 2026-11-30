# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Private zero-strain coordinate view with the full first strain derivative.

The source proof admits only freshly constructed I+sym(eps), eps=0. This is
not a generic bmm replacement and is not valid for finite strain or training.
"""
from contextlib import contextmanager
import hashlib
import inspect
from pathlib import Path
import textwrap
import torch
from torch.autograd.function import once_differentiable


class IdentityStrain(torch.autograd.Function):
    @staticmethod
    def forward(ctx, positions, transform):
        if (positions.dtype != torch.float64 or transform.dtype != torch.float64
                or positions.ndim != 3 or positions.shape[0] != 1
                or positions.shape[2] != 3 or transform.shape != (1, 3, 3)
                or not positions.is_contiguous() or positions.device != transform.device):
            raise RuntimeError('identity strain requires contiguous FP64 batch-one inputs')
        ctx.save_for_backward(positions)
        return positions.view_as(positions)

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        positions, = ctx.saved_tensors
        if not gradient.is_contiguous():
            raise RuntimeError('identity strain gradient layout changed')
        if gradient.device.type == 'cuda':
            from erstream.backends.dpa4c.runtime_ops.dpa4clr_cell_reduce import position_force_sum
            transform_grad = position_force_sum(positions[0], gradient[0])
        else:
            # CPU oracle for the derivative contract, not a production route.
            transform_grad = positions.transpose(1, 2) @ gradient
        return gradient, transform_grad


@contextmanager
def identity_strain_coordinates():
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_lr_input_views as views
    from deepmd_lr.nvalchemi import driver
    original = views.readonly_lr_inputs
    record = dict(programs=[], forward_calls=0, backward_calls=0,
                  contract='fresh zero symmetric strain; readonly coordinate alias; identity coordinate VJP and bounded full transform VJP')

    def apply(positions, transform):
        record['forward_calls'] += 1
        result = IdentityStrain.apply(positions, transform)
        result.register_hook(lambda gradient: record.__setitem__('backward_calls', record['backward_calls']+1))
        return result

    @contextmanager
    def factory(output):
        with original(output) as parent:
            compiled = inspect.getclosurevars(driver._long_range_global).nonlocals['compiled']
            source = Path(parent['source']).read_text()
            strain_source = textwrap.dedent(inspect.getsource(compiled.__globals__['_symmetric_strain']))
            expected = ('eps = torch.zeros((*batch, 3, 3), dtype=dtype, device=device, requires_grad=True)',
                        'identity = torch.eye(3, dtype=dtype, device=device).expand(*batch, 3, 3)',
                        'return eps, identity + 0.5 * (eps + eps.transpose(-1, -2))')
            if not all(strain_source.count(line) == 1 for line in expected):
                raise ValueError('zero symmetric strain producer changed')
            old = 'coord_in = torch.bmm(coord_t, transform)'
            if source.count(old) != 1 or source.count('eps, strain = _symmetric_strain(dtype, device)') != 1 or source.count('transform = strain.transpose(-1, -2).unsqueeze(0)') != 1:
                raise ValueError('global coordinate strain source changed')
            lowered = source.replace(old, 'coord_in = identity_strain_view(coord_t, transform)')
            path = Path(output)/'lr_identity_strain.py';path.write_text(lowered)
            namespace = dict(compiled.__globals__, identity_strain_view=apply)
            exec(compile(lowered, str(path), 'exec'), namespace)
            old_code = compiled.__code__
            compiled.__globals__['identity_strain_view'] = apply
            compiled.__code__ = namespace[compiled.__name__].__code__
            record['programs'].append(dict(source=str(path), source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                lowered_sha256=hashlib.sha256(lowered.encode()).hexdigest(), strain_producer_sha256=hashlib.sha256(strain_source.encode()).hexdigest()))
            try:
                yield parent
            finally:
                compiled.__code__ = old_code
                compiled.__globals__.pop('identity_strain_view', None)

    views.readonly_lr_inputs = factory
    try:
        yield record
    finally:
        views.readonly_lr_inputs = original
