# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Borrow readonly LR first-gradient inputs within a guarded inference call."""
from contextlib import contextmanager
import hashlib,inspect,textwrap
from pathlib import Path
import torch


@contextmanager
def readonly_lr_inputs(output):
    from deepmd_lr.nvalchemi import driver
    from erstream.backends.dpa4c.runtime_ops import sto_inference_executor as executor
    original=driver._long_range_global;signature=inspect.signature(original)
    source=textwrap.dedent(inspect.getsource(original))
    replacements=[('coord.detach().reshape(1, n_atoms, 3).clone().requires_grad_(True)',
        'coord.detach().reshape(1, n_atoms, 3).requires_grad_(True)'),
        ('raw_charge.detach().reshape(1, n_atoms).clone().requires_grad_(True)',
        'raw_charge.detach().reshape(1, n_atoms).requires_grad_(True)')]
    lowered=source
    for old,new in replacements:
        if lowered.count(old)!=1:raise ValueError('LR readonly input source contract changed')
        lowered=lowered.replace(old,new)
    output=Path(output);output.mkdir(parents=True,exist_ok=True);path=output/'lr_readonly_inputs.py';path.write_text(lowered)
    namespace=dict(original.__globals__);exec(compile(lowered,str(path),'exec'),namespace);compiled=namespace[original.__name__]
    record=dict(calls=0,fallback_calls=0,source=str(path),source_sha256=hashlib.sha256(lowered.encode()).hexdigest(),
        original_sha256=hashlib.sha256(source.encode()).hexdigest(),
        contract='active single-stream FP64 PME inference with virial; input values read-only through completed first backward')
    def evaluate(*a,**kw):
        bound=signature.bind(*a,**kw);bound.apply_defaults();v=bound.arguments
        coord=v['coord'];raw=v['raw_charge'];term=v['term'] if v['term'] is not None else v['model'].long_range_energy
        supported=(executor.ACTIVE.get() is not None and coord.device.type=='cuda' and
            coord.dtype==raw.dtype==torch.float64 and coord.is_contiguous() and raw.is_contiguous()
            and coord.device==raw.device and v['compute_virial'] and getattr(term,'method',None)=='pme')
        if not supported:
            record['fallback_calls']+=1;return original(*a,**kw)
        record['calls']+=1
        # Use the currently scoped projection lowering; keep its reference guard.
        compiled.__globals__['project_to_total_charge']=driver.project_to_total_charge
        return compiled(*a,**kw)
    driver._long_range_global=evaluate
    try:yield record
    finally:driver._long_range_global=original
