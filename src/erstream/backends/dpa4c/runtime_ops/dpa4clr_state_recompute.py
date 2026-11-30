# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Route a state-recomputed descriptor through its matching forward ABI."""
from contextlib import contextmanager
import hashlib
import inspect
import textwrap


@contextmanager
def state_recomputed_forward():
    from erstream.backends.dpa4c.runtime_ops import sto_inference_executor as executor
    original=executor.InferenceExecutor.descriptor_forward
    source=textwrap.dedent(inspect.getsource(original))
    old='if self.pair_tables is not None else torch.ops.deepmd.dpa4c_graph_compress'
    if source.count(old)!=1:raise ValueError('descriptor-forward source contract changed')
    lowered=source.replace(old,'if self.pair_tables is not None or self.record.get("recompute_state") else torch.ops.deepmd.dpa4c_graph_compress')
    namespace=dict(executor.__dict__)
    exec(compile(lowered,__file__,'exec'),namespace)
    executor.InferenceExecutor.descriptor_forward=namespace['descriptor_forward']
    try:yield dict(original_method_sha256=hashlib.sha256(source.encode()).hexdigest(),lowered_method_sha256=hashlib.sha256(lowered.encode()).hexdigest())
    finally:executor.InferenceExecutor.descriptor_forward=original
