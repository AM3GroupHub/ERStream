# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Stream descriptor tiles through both heads before the global PME barrier."""
from contextlib import contextmanager
import hashlib,inspect,textwrap
from pathlib import Path
from types import MethodType
import torch
from ..config import resolve_config, validate_tile_recipe

def once(s,a,b):
    if s.count(a)!=1:raise ValueError('streamed-head source contract changed: '+a[:80])
    return s.replace(a,b)

@contextmanager
def streamed_fitting(local,invocation,executor,*,config=None):
    config=resolve_config(config)
    validate_tile_recipe(config,dict(node_tile=config.node_tile),executor.record)
    from deepmd.kernels.cuda.graph_fitting import fitting_eligible
    fit=local.atomic_model.fitting_net
    if fit.training or not fitting_eligible(fit) or executor.charge_graphs is not None:
        raise ValueError('streamed heads require frozen eligible scalar heads')
    sentinel=object();previous=fit.__dict__.get('call_graph',sentinel)
    forward,source_sha=executor.stream_forward_program
    def call_graph(self,descriptor,atype,gr=None,g2=None,h2=None,fparam=None,aparam=None):
        if gr is not None or g2 is not None or h2 is not None or fparam is not None or aparam is not None:
            raise ValueError('unsupported streamed fitting inputs')
        if invocation.energy_leaf is not None or descriptor.shape!=(len(atype),0):
            raise ValueError('streamed fitting requires one empty descriptor marker')
        if not executor.record.get('tile_local_charge_vjp'):raise ValueError('streamed heads require dual-local reverse ABI')
        n=len(atype);device=descriptor.device;dtype=invocation.charge_feature_dtype
        energy=torch.empty((n,1),device=device,dtype=torch.float64)
        raw=torch.empty(n,device=device,dtype=dtype)
        bias=self.bias_atom_e.to(torch.float64).reshape(-1,1)[:,0].contiguous()
        unit=torch.ones(1,device=device,dtype=torch.float64)
        with torch.no_grad():
            for begin,count in config.tiles(n):
                features,state=executor.forward_tile(*invocation.inputs,begin,count)
                values=forward(self,features,atype[begin:begin+count],unit,bias)
                energy[begin:begin+count].copy_(values.reshape(count,1))
                charge_input=features.to(dtype)
                charge=local.charge_fitting.call_graph(charge_input,atype[begin:begin+count],gr=None)['charge'].reshape(-1)
                raw[begin:begin+count].copy_(charge)
                executor.stream_record['initial_forward_tiles']+=1
                executor.stream_record['maximum_tile_nodes']=max(executor.stream_record['maximum_tile_nodes'],count)
                del features,state,values,charge_input,charge
        invocation.fitting_net=self;invocation.fitting_source_sha256=source_sha
        invocation.charge_fitting=local.charge_fitting;invocation.raw_charge_owned=raw
        invocation.energy_leaf=energy.detach().requires_grad_(True)
        executor.stream_record['head_forward_calls']+=1
        return {self.var_name:invocation.energy_leaf}
    fit.call_graph=MethodType(call_graph,fit)
    try:yield
    finally:
        if previous is sentinel:del fit.call_graph
        else:fit.call_graph=previous

def charges_from_stream(self,local,captured,types,n_owned):
    from erstream.backends.dpa4c.runtime_ops import sto_inference_executor as base
    invocation=base.ACTIVE.get()
    if invocation is None or captured['rot_mat'] is not None or captured['features'].shape!=(n_owned,0):
        raise ValueError('streamed charges require the captured empty descriptor marker')
    raw=invocation.raw_charge_owned
    if raw.shape!=(n_owned,):raise ValueError('streamed raw-charge shape mismatch')
    invocation.raw_charge_owned=None
    self.dual_record['charge_forward_calls']+=1
    return raw,torch.empty((n_owned,0),device=raw.device,dtype=torch.float32)

@contextmanager
def streamed_head_executor(*,config=None):
    config=resolve_config(config)
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_dual_deferred as dual
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_tile_moments as moment
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_local_virial as local
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_deferred_vjp as deferred
    from erstream.backends.dpa4c.runtime_ops import sto_inference_executor as base
    original=dual.dual_deferred_executor
    record=dict(contexts=0,head_forward_calls=0,initial_forward_tiles=0,maximum_tile_nodes=0,
        full_descriptor_allocations=0,full_charge_vjp_allocations=0,programs=[],
        contract='frozen C32/L2 non-spin scalar node-local heads; single-stream full-BEC first-gradient inference',
        buffers=dict(descriptor='fresh local tile; last reader charge forward; released before next tile',
            state='fresh local tile; unused initial state released; reverse state regenerated after PME',
            raw_charge='full node axis; original graph feature dtype; retained for global constraint',
            energy='full node axis FP64; original atomic masks/statistics determine seed',
            charge_vjp='independent local FP32 cotangent; consumed before tile release'))
    @contextmanager
    def dual_context():
        with original() as dual_record:
            old_moment=moment.tiled_moment_executor
            @contextmanager
            def moment_context(output):
                with old_moment(output) as moment_record:
                    old_local=local.local_virial_executor
                    @contextmanager
                    def local_context(*,config=config):
                        with old_local(config=config) as local_record:
                            old_schedule=deferred.deferred_executor
                            @contextmanager
                            def schedule(*a,**kw):
                                with old_schedule(*a,**kw) as lowering:
                                    from erstream.backends.dpa4c.runtime_ops.dpa4clr_deferred_vjp import energy_forward_lowering
                                    cls=base.InferenceExecutor
                                    cls.stream_forward_program=energy_forward_lowering()
                                    old_forward,old_charge,old_evaluate=cls.descriptor_forward,cls.charge_and_derivative,cls.evaluate
                                    forward=textwrap.dedent(inspect.getsource(old_forward))
                                    forward=once(forward,'        desc, state = forward(*inputs)',
                                        '        desc = torch.empty((len(atype),0),device=graph.edge_vec.device,dtype=torch.float32)\n'
                                        '        state = torch.empty((len(atype),0),device=graph.edge_vec.device,dtype=torch.float32)')
                                    forward=once(forward,'    return invocation.descriptor.to(graph.edge_vec.dtype)',
                                        '    invocation.charge_feature_dtype = graph.edge_vec.dtype\n'
                                        '    return invocation.descriptor.to(graph.edge_vec.dtype)')
                                    evaluate=textwrap.dedent(inspect.getsource(old_evaluate))
                                    evaluate=once(evaluate,'deferred_fitting(local.atomic_model, invocation)','streamed_fitting(local, invocation, self)')
                                    generated=forward+'\n'+evaluate;path=Path(output)/'streamed_heads_executor.py';path.write_text(generated)
                                    namespace=dict(old_evaluate.__globals__);namespace.update(old_forward.__globals__)
                                    namespace.update(streamed_fitting=lambda local,invocation,executor: streamed_fitting(local,invocation,executor,config=config))
                                    exec(compile(generated,str(path),'exec'),namespace)
                                    cls.descriptor_forward=namespace['descriptor_forward'];cls.charge_and_derivative=charges_from_stream;cls.evaluate=namespace['evaluate'];cls.stream_record=record
                                    record['contexts']+=1;record['programs'].append(dict(source=str(path),sha256=hashlib.sha256(generated.encode()).hexdigest()))
                                    try:yield lowering
                                    finally:cls.descriptor_forward=old_forward;cls.charge_and_derivative=old_charge;cls.evaluate=old_evaluate;del cls.stream_record,cls.stream_forward_program
                            deferred.deferred_executor=schedule
                            try:yield local_record
                            finally:deferred.deferred_executor=old_schedule
                    local.local_virial_executor=local_context
                    try:yield moment_record
                    finally:local.local_virial_executor=old_local
            moment.tiled_moment_executor=moment_context
            try:yield dual_record
            finally:moment.tiled_moment_executor=old_moment
    dual.dual_deferred_executor=dual_context
    try:yield record
    finally:dual.dual_deferred_executor=original
