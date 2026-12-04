# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Experimental bounded energy input-VJP executor across the global PME barrier.

Only the existing C32/L2 non-spin, single-replica BEC inference ABI is lowered.
The original atomic model still computes the upstream energy seed. Native
reverse consumes each local energy gradient before the workspace is retired.
"""
from contextlib import contextmanager
import hashlib
import inspect
import textwrap
from functools import partial
from types import MethodType

import torch


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError('deferred executor source contract changed: ' + old[:100])
    return source.replace(old, new)


def energy_forward_lowering():
    from erstream.backends.dpa4c.runtime_ops import sto_tensor_fitting_v2 as tensor
    source = textwrap.dedent(inspect.getsource(tensor.energy_gradient))
    start = source.index('            for w, b, res, pre, wt in reversed(')
    source.index('    return energy, descriptor', start)  # fail closed if the upstream body changed
    lowered = source[:start] + '    return energy\n'
    lowered = once(lowered, 'def energy_gradient(', 'def energy_forward(')
    lowered = once(lowered, 'assert descriptor.dtype == torch.float32 and descriptor.is_contiguous()',
                   'assert descriptor.dtype in (torch.float32, torch.float64)')
    lowered = once(lowered, '    transposes = packed if packed is not None else [w.T.contiguous() for w in net.weights]\n', '')
    lowered = once(lowered, '            x = descriptor[start : start + node_tile()]',
                   '            x = descriptor[start : start + node_tile()].to(torch.float32).contiguous()')
    lowered = once(lowered, '            pres = []\n', '')
    lowered = once(lowered, '                pres.append(pre)\n', '')
    namespace = dict(tensor.__dict__)
    exec(compile(lowered, __file__, 'exec'), namespace)
    return namespace['energy_forward'], hashlib.sha256(source.encode()).hexdigest()


@contextmanager
def deferred_fitting(atomic_model, invocation, *, forward_program=None):
    from deepmd.kernels.cuda.graph_fitting import fitting_eligible
    fit = atomic_model.fitting_net
    if fit.training or not fitting_eligible(fit):
        raise ValueError('deferred fitting requires eligible frozen energy fitting')
    forward, source_digest = forward_program if forward_program is not None else energy_forward_lowering()
    sentinel = object()
    previous = fit.__dict__.get('call_graph', sentinel)

    def call_graph(self, descriptor, atype, gr=None, g2=None, h2=None, fparam=None, aparam=None):
        if fparam is not None or aparam is not None or descriptor.device.type != 'cuda':
            raise ValueError('unsupported deferred fitting inputs')
        if invocation.energy_leaf is not None:
            raise RuntimeError('multiple deferred energy fitting calls')
        with torch.no_grad():
            energy = forward(self, descriptor, atype.contiguous(),
                torch.ones(len(descriptor), dtype=torch.float64, device=descriptor.device),
                self.bias_atom_e.to(torch.float64).reshape(-1, 1)[:, 0].contiguous())
        invocation.fitting_net = self
        invocation.fitting_source_sha256 = source_digest
        invocation.energy_leaf = energy.detach().requires_grad_(True)
        # No full-size input-gradient owner is created here.
        assert invocation.energy_derivative is None
        return {self.var_name: invocation.energy_leaf}

    fit.call_graph = MethodType(call_graph, fit)
    try:
        yield
    finally:
        if previous is sentinel:
            del fit.call_graph
        else:
            fit.call_graph = previous


@contextmanager
def deferred_executor(readout_build):
    from erstream.backends.dpa4c.runtime_ops import sto_inference_executor as base
    from erstream.backends.dpa4c.runtime_ops.dpa4clr_state_readout import StateReadoutProgram
    original = base.InferenceExecutor
    readout = StateReadoutProgram(readout_build)
    # Compile the model-specific schedule once, before timed inference.
    forward_program = energy_forward_lowering()
    charge_source = textwrap.dedent(inspect.getsource(original.charge_and_derivative))
    charge_lowered = once(charge_source,
        'if invocation is None or invocation.energy_derivative is None:',
        'if invocation is None or invocation.energy_leaf is None:')
    charge_lowered = once(charge_lowered,
        '        if owned.untyped_storage().data_ptr() == invocation.energy_derivative.untyped_storage().data_ptr():\n'
        '            raise ValueError("energy and charge derivatives require distinct storage")\n', '')
    evaluate_source = textwrap.dedent(inspect.getsource(original.evaluate))
    evaluate_lowered = once(evaluate_source, 'owned_fitting(local.atomic_model, invocation)',
        'deferred_fitting(local.atomic_model, invocation)')
    evaluate_lowered = once(evaluate_lowered,
        'if born_d.shape != invocation.energy_derivative.shape or raw.numel() != len(born_d):',
        'if born_d.shape != (len(invocation.state), 144) or raw.numel() != len(born_d):')
    evaluate_lowered = once(evaluate_lowered,
        'force, born, virial_tiles = dual_operation(self.operation, born_d,\n'
        '                invocation.energy_derivative, weights, seed, invocation.state, *invocation.inputs)',
        'force, born, virial_tiles = self.reverse_tiles(invocation, born_d, weights, seed)')
    namespace = dict(base.__dict__, deferred_fitting=partial(deferred_fitting, forward_program=forward_program))
    exec(compile(charge_lowered + '\n' + evaluate_lowered, __file__, 'exec'), namespace)

    class DeferredExecutor(original):
        charge_and_derivative = namespace['charge_and_derivative']
        evaluate = namespace['evaluate']

        def __init__(self, operation, record):
            super().__init__(operation, record)
            if not record.get('tile_local_energy_vjp') or not (self.early_heads and self.tiled_charge and self.reuse_descriptor):
                raise ValueError('deferred VJP requires explicit tile ABI and early tiled descriptor donation')
            self.tile_operation = getattr(torch.ops, record['namespace']).dpa4c_graph_compress_backward_tile
            self.calls['deferred_vjp_tiles'] = 0
            self.calls['full_energy_vjp_allocations'] = 0
            self.packed_fitting = None
            self.packed_signature = None
            self.packed_ready = None

        def descriptor_forward(self, *args, **kwargs):
            result = super().descriptor_forward(*args, **kwargs)
            invocation = base.ACTIVE.get()
            invocation.readout_divisors = readout.prepare(invocation)
            return result

        def reverse_tiles(self, invocation, born_d, weights, seed):
            from deepmd.kernels.cuda.graph_fitting import fitting_operator_arguments
            from erstream.backends.dpa4c.runtime_ops.sto_tensor_fitting_v2 import energy_gradient
            assert invocation.energy_derivative is None
            n = len(invocation.state)
            fit = invocation.fitting_net
            net = fitting_operator_arguments(fit)
            signature = (id(fit), tuple((p.data_ptr(), p._version) for p in fit.parameters()))
            if signature != self.packed_signature:
                self.packed_fitting = [weight.T.contiguous() for weight in net.weights]
                self.packed_signature = signature
                self.packed_ready = torch.cuda.Event()
                self.packed_ready.record(torch.cuda.current_stream(born_d.device))
            torch.cuda.current_stream(born_d.device).wait_event(self.packed_ready)
            packed = self.packed_fitting
            atom_bias = fit.bias_atom_e.to(torch.float64).reshape(-1, 1)[:, 0].contiguous()
            options = dict(device=born_d.device, dtype=torch.float64)
            force = torch.zeros((n, 3), **options)
            born = torch.zeros((n, 3, 3), **options)
            virial = torch.empty((n, 9), **options)
            types = invocation.inputs[5]
            with torch.no_grad():
                for begin in range(0, n, 32768):
                    count = min(32768, n - begin)
                    features = readout.tile(invocation, invocation.readout_divisors, begin, count)
                    ignored_energy, gradient = energy_gradient(fit, features, types[begin:begin+count],
                        torch.ones(count, **options), atom_bias, packed=packed)
                    assert gradient is features and gradient.shape == (count, 144)
                    self.tile_operation(born_d, gradient, weights, seed, invocation.state,
                        *invocation.inputs, False, begin, count, force, born, virial)
                    self.calls['deferred_vjp_tiles'] += 1
                    del features, gradient, ignored_energy
            invocation.readout_divisors = invocation.fitting_net = None
            return force, born, virial

    base.InferenceExecutor = DeferredExecutor
    try:
        yield dict(evaluate_source_sha256=hashlib.sha256(evaluate_source.encode()).hexdigest(),
            charge_source_sha256=hashlib.sha256(charge_source.encode()).hexdigest(),
            fitting_source_sha256=forward_program[1],
            scope='Experimental tile-local VJP; native FP64 accumulators; global PME barrier unchanged')
    finally:
        base.InferenceExecutor = original
