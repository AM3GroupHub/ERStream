# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Bounded moment regeneration across the PME barrier; no global saved state."""
from contextlib import contextmanager
import hashlib,inspect,textwrap
from pathlib import Path


def once(source,old,new):
    if source.count(old)!=1:raise ValueError('moment executor source contract changed: '+old[:80])
    return source.replace(old,new)


@contextmanager
def tiled_moment_executor(output):
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_local_virial as local
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_deferred_vjp as deferred
    from erstream.backends.dpa4c.runtime_ops import sto_inference_executor as base
    original=local.local_virial_executor
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    moment_record=dict(contexts=0,forward_calls=0,regenerated_tiles=0,full_saved_state_allocations=0,programs=[])
    @contextmanager
    def factory(*,config=None):
        with original(config=config) as record:
            previous=deferred.deferred_executor
            @contextmanager
            def schedule(*a,**kw):
                with previous(*a,**kw) as lowering:
                    cls=base.InferenceExecutor
                    old_forward=cls.descriptor_forward;old_reverse=cls.reverse_tiles
                    source=textwrap.dedent(inspect.getsource(cls.__mro__[1].descriptor_forward))
                    source=once(source,'if self.pair_tables is not None else torch.ops.deepmd.dpa4c_graph_compress',
                        'if self.pair_tables is not None or self.record.get("tile_moment_recompute") else torch.ops.deepmd.dpa4c_graph_compress')
                    source=once(source,'        desc, state = forward(*inputs)',
                        '        if not self.record.get("tile_moment_recompute"):\n            raise ValueError("moment replay requires matching native ABI")\n        desc, state = forward(*inputs)\n        assert state.shape == (len(atype), 0) and state.numel() == 0\n        self.forward_tile = getattr(torch.ops, self.record["namespace"]).dpa4c_graph_compress_forward_tile\n        moment_record["forward_calls"] += 1')
                    reverse=textwrap.dedent(inspect.getsource(old_reverse))
                    reverse=once(reverse,'features = readout.tile(invocation, invocation.readout_divisors, begin,count)',
                        'features,tile_state = self.forward_tile(*invocation.inputs,begin,count)\n            moment_record["regenerated_tiles"] += 1')
                    reverse=once(reverse,'self.tile_operation(born_d,gradient,weights,seed,invocation.state,',
                        'self.tile_operation(born_d,gradient,weights,seed,tile_state,')
                    reverse=once(reverse,'del features,gradient,ignored','del features,gradient,ignored,tile_state')
                    generated=source+'\n'+reverse
                    path=output/'moment_executor.py';path.write_text(generated)
                    namespace=dict(base.__dict__,record=record,moment_record=moment_record)
                    exec(compile(generated,str(path),'exec'),namespace)
                    cls.descriptor_forward=namespace['descriptor_forward'];cls.reverse_tiles=namespace['reverse']
                    moment_record['contexts']+=1
                    moment_record['programs'].append(dict(source=str(path),sha256=hashlib.sha256(generated.encode()).hexdigest()))
                    try:yield lowering
                    finally:cls.descriptor_forward=old_forward;cls.reverse_tiles=old_reverse
            deferred.deferred_executor=schedule
            try:yield record
            finally:deferred.deferred_executor=previous
    local.local_virial_executor=factory
    try:yield moment_record
    finally:local.local_virial_executor=original
