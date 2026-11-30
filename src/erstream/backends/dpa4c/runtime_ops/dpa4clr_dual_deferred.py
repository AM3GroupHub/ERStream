# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Regenerate both fitting input VJPs after PME, with explicit local ownership."""
from contextlib import contextmanager
import hashlib,inspect,textwrap
from pathlib import Path
import torch

def once(s,a,b):
    if s.count(a)!=1:raise ValueError('dual-deferred executor source contract changed: '+a[:100])
    return s.replace(a,b)

def charge_forward(self,local,captured,types,n_owned):
    from deepmd.kernels.cuda.graph_fitting import node_tile
    from erstream.backends.dpa4c.runtime_ops import sto_inference_executor as base
    invocation=base.ACTIVE.get();features=captured['features']
    if not self.record.get('tile_local_charge_vjp') or invocation is None or self.charge_graphs is not None:
        raise ValueError('dual deferred requires its native ABI and eager scalar charge head')
    if captured['rot_mat'] is not None or len(features)!=n_owned:
        raise ValueError('dual deferred requires node-local scalar whole-system features')
    invocation.charge_fitting=local.charge_fitting
    invocation.charge_feature_dtype=features.dtype
    raw=torch.empty(n_owned,device=features.device,dtype=features.dtype)
    with torch.no_grad():
        for begin in range(0,n_owned,node_tile()):
            end=min(n_owned,begin+node_tile())
            charge=local.charge_fitting.call_graph(features[begin:end].detach(),types[begin:end],gr=None)['charge'].reshape(-1)
            raw[begin:end].copy_(charge);del charge
    dual_record=self.dual_record
    dual_record['charge_forward_calls']+=1
    # The marker retains the node axis, but owns no cotangent storage.
    return raw,torch.empty((n_owned,0),device=features.device,dtype=torch.float32)

def charge_tile(invocation,features,types,record):
    # Reproduce the original descriptor cast and FP64->FP32 cast VJP.
    # Complete charge autograd before energy_gradient overwrites features.
    with torch.enable_grad():
        leaf=features.detach().to(invocation.charge_feature_dtype).requires_grad_(True)
        charge=invocation.charge_fitting.call_graph(leaf,types,gr=None)['charge'].reshape(-1)
        (gradient,)=torch.autograd.grad(charge.sum(),leaf)
    born=gradient.to(torch.float32).contiguous()
    # Even for a FP32 feature contract this is independent gradient storage.
    if born.untyped_storage().data_ptr()==features.untyped_storage().data_ptr():
        raise RuntimeError('local charge cotangent must not alias features')
    record['charge_vjp_tiles']+=1
    return born

@contextmanager
def dual_deferred_executor():
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_tile_moments as moment
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_local_virial as local
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_deferred_vjp as deferred
    from erstream.backends.dpa4c.runtime_ops import sto_inference_executor as base
    original=moment.tiled_moment_executor
    record=dict(contexts=0,charge_forward_calls=0,charge_vjp_tiles=0,full_charge_vjp_allocations=0,programs=[])
    @contextmanager
    def moments(output):
        with original(output) as old_record:
            previous=local.local_virial_executor
            @contextmanager
            def factory(*,config=None):
                with previous(config=config) as local_record:
                    old_schedule=deferred.deferred_executor
                    @contextmanager
                    def schedule(*a,**kw):
                        with old_schedule(*a,**kw) as lowering:
                            cls=base.InferenceExecutor
                            old_charge,old_reverse,old_evaluate=cls.charge_and_derivative,cls.reverse_tiles,cls.evaluate
                            reverse=textwrap.dedent(inspect.getsource(old_reverse))
                            reverse=once(reverse,'            ignored,gradient = energy_gradient(',
                                '            born_tile = charge_tile(invocation,features,types[begin:begin+count],dual_record)\n            ignored,gradient = energy_gradient(')
                            reverse=once(reverse,'self.tile_operation(born_d,gradient,weights,seed,tile_state,','self.tile_operation(born_tile,gradient,weights,seed,tile_state,')
                            reverse=once(reverse,'del features,gradient,ignored,tile_state','del features,gradient,ignored,tile_state,born_tile')
                            reverse=once(reverse,'invocation.readout_divisors = invocation.fitting_net = None','invocation.readout_divisors = invocation.fitting_net = invocation.charge_fitting = None')
                            # The parent evaluate was exec-compiled against a different
                            # source file; reconstruct from its real base method instead
                            # of treating misleading inspect line numbers as source.
                            evaluate=textwrap.dedent(inspect.getsource(cls.__mro__[1].evaluate))
                            evaluate=once(evaluate,'owned_fitting(local.atomic_model, invocation)',
                                'deferred_fitting(local.atomic_model, invocation)')
                            evaluate=once(evaluate,'born_d.shape != invocation.energy_derivative.shape or raw.numel() != len(born_d):',
                                'born_d.shape != (len(invocation.state), 0) or raw.numel() != len(born_d):')
                            evaluate=once(evaluate,'force, born, virial_tiles = dual_operation(self.operation, born_d,\n'
                                '                invocation.energy_derivative, weights, seed, invocation.state, *invocation.inputs)',
                                'force, born, virial_tiles = self.reverse_tiles(invocation, born_d, weights, seed)')
                            generated=reverse+'\n'+evaluate
                            path=Path(output)/'dual_deferred_executor.py';path.write_text(generated)
                            namespace=dict(old_reverse.__globals__);namespace.update(old_evaluate.__globals__)
                            # old reverse captures the qualified local/moment records.
                            namespace.update(old_reverse.__globals__)
                            namespace.update(charge_tile=charge_tile,dual_record=record)
                            exec(compile(generated,str(path),'exec'),namespace)
                            cls.charge_and_derivative=charge_forward;cls.reverse_tiles=namespace['reverse'];cls.evaluate=namespace['evaluate'];cls.dual_record=record
                            record['contexts']+=1;record['programs'].append(dict(source=str(path),sha256=hashlib.sha256(generated.encode()).hexdigest()))
                            try:yield lowering
                            finally:
                                cls.charge_and_derivative=old_charge;cls.reverse_tiles=old_reverse;cls.evaluate=old_evaluate;del cls.dual_record
                    deferred.deferred_executor=schedule
                    try:yield local_record
                    finally:deferred.deferred_executor=old_schedule
            local.local_virial_executor=factory
            try:yield old_record
            finally:local.local_virial_executor=previous
    moment.tiled_moment_executor=moments
    try:yield record
    finally:moment.tiled_moment_executor=original
