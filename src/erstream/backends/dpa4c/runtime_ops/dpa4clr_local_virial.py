# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Retire each virial tile after FP64 reduction into a fixed-size accumulator."""
from contextlib import contextmanager
import torch
from ..config import resolve_config


@contextmanager
def local_virial_executor(*,config=None):
    config=resolve_config(config)
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_deferred_vjp as deferred
    from erstream.backends.dpa4c.runtime_ops import sto_inference_executor as base
    original = deferred.deferred_executor
    record = dict(contexts=0, reduced_tiles=0, full_virial_partial_allocations=0)

    @contextmanager
    def schedule(*args, **kwargs):
        with original(*args, **kwargs) as lowering:
            from erstream.backends.dpa4c.runtime_ops.dpa4clr_state_readout import StateReadoutProgram
            readout = StateReadoutProgram(args[0] if args else kwargs['readout_build'])
            cls = base.InferenceExecutor
            previous = cls.reverse_tiles
            sentinel = object()
            previous_config = cls.__dict__.get("tile_config", sentinel)
            cls.tile_config = config
            def reverse(self, invocation, born_d, weights, seed):
                self.tile_config.validate_native(self.record)
                if not self.record.get('tile_local_virial'):
                    raise ValueError('local virial executor requires matching native tile ABI')
                from deepmd.kernels.cuda.graph_fitting import fitting_operator_arguments
                from erstream.backends.dpa4c.runtime_ops.sto_tensor_fitting_v2 import energy_gradient
                assert invocation.energy_derivative is None
                n = len(invocation.state)
                fit = invocation.fitting_net
                net = fitting_operator_arguments(fit)
                signature = (id(fit), tuple((p.data_ptr(),p._version) for p in fit.parameters()))
                if signature != self.packed_signature:
                    self.packed_fitting = [w.T.contiguous() for w in net.weights]
                    self.packed_signature = signature
                    self.packed_ready = torch.cuda.Event()
                    self.packed_ready.record(torch.cuda.current_stream(born_d.device))
                torch.cuda.current_stream(born_d.device).wait_event(self.packed_ready)
                bias = fit.bias_atom_e.to(torch.float64).reshape(-1,1)[:,0].contiguous()
                options = dict(device=born_d.device,dtype=torch.float64)
                force = torch.zeros((n,3), **options)
                born = torch.zeros((n,3,3), **options)
                virial = torch.zeros((1,9), **options)
                workspace = torch.empty((self.tile_config.virial_workspace_nodes(n),9), **options)
                types = invocation.inputs[5]
                with torch.no_grad():
                    for begin,count in self.tile_config.tiles(n):
                        features = readout.tile(invocation, invocation.readout_divisors, begin,count)
                        ignored,gradient = energy_gradient(fit,features,types[begin:begin+count],
                            torch.ones(count,**options),bias,packed=self.packed_fitting)
                        partial = workspace[:count]
                        self.tile_operation(born_d,gradient,weights,seed,invocation.state,
                            *invocation.inputs,False,begin,count,force,born,partial)
                        virial.add_(partial.sum(0).reshape(1,9))
                        record['reduced_tiles'] += 1
                        self.calls['deferred_vjp_tiles'] += 1
                        del features,gradient,ignored
                invocation.readout_divisors = invocation.fitting_net = None
                return force,born,virial
            cls.reverse_tiles = reverse
            record['contexts'] += 1
            try:
                yield lowering
            finally:
                cls.reverse_tiles = previous
                if previous_config is sentinel:
                    del cls.tile_config
                else:
                    cls.tile_config = previous_config
    deferred.deferred_executor = schedule
    try:
        yield record
    finally:
        deferred.deferred_executor = original
