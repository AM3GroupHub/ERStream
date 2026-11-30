# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Owned immutable charge mask replaces a redundant PME type cache.

Frozen whole-system inference only. Restore the device cache after the enclosing
graph owner has retired, rather than allocating it at the capacity peak.
"""
import ast
from contextlib import contextmanager
import hashlib
import inspect
from pathlib import Path
import textwrap
import weakref


HEAD_PRIMER_MODULE = 'erstream.backends.dpa4c.runtime_ops.sto_pme_plan'
HEAD_PRIMER_SHA256 = '8bf1fac16b82f78737ae23d3a57d84bda5926549b256d0f038cdd63e72993392'


def primer_error(original):
    """Cold diagnostic; source discovery failures must still fail closed."""
    from . import sto_pme_plan as producer
    path = None
    digest = None
    try:
        path = inspect.getsourcefile(original)
        if path is not None:
            digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except (TypeError, OSError):
        pass
    binding = producer._active_head_primer
    upstream = binding[2] if binding is not None else original
    is_deepmd = (original is upstream and
                 getattr(upstream, '__module__', None) == 'deepmd_lr.nvalchemi.evaluator')
    return ValueError(
        'bounded cold fitting primer source changed: '
        f'module={getattr(original, "__module__", None)!r}, '
        f'name={getattr(original, "__name__", None)!r}, '
        f'getsourcefile={path!r}, sha256={digest!r}, '
        f'is_original_deepmd_lr={is_deepmd}, '
        f'is_installed_primer={binding is not None and original is binding[0]}')


def prove_head_primer(original):
    """Require the live installed producer, unchanged code and pinned file."""
    from . import sto_pme_plan as producer
    binding = producer._active_head_primer
    try:
        path = inspect.getsourcefile(original)
        valid = (binding is not None and original is binding[0]
                 and original.__code__ is binding[1]
                 and original.__module__ == HEAD_PRIMER_MODULE
                 and original.__name__ == 'call' and path is not None
                 and Path(path).resolve() == Path(producer.__file__).resolve()
                 and hashlib.sha256(Path(path).read_bytes()).hexdigest() == HEAD_PRIMER_SHA256)
    except (AttributeError, TypeError, OSError):
        valid = False
    if not valid:
        raise primer_error(original)
    return HEAD_PRIMER_SHA256


def prove_mask_sources(charge_source,atom_source):
    def body(source,name):
        fn=ast.parse(source).body[0]
        if not isinstance(fn,ast.FunctionDef) or fn.name!=name:raise ValueError('charge mask producer changed')
        nodes=fn.body
        if nodes and isinstance(nodes[0],ast.Expr) and isinstance(nodes[0].value,ast.Constant) and isinstance(nodes[0].value.value,str):nodes=nodes[1:]
        return [ast.unparse(n) for n in nodes]
    if body(charge_source,'charge_mask')!=[
        'mask = model.atomic_model.make_atom_mask(atype).bool()',
        'for atom_type in model.charge_fitting.exclude_types:\n    mask = mask & (atype != atom_type)',
        'return mask']:raise ValueError('charge mask semantics changed')
    if body(atom_source,'make_atom_mask')!=['return atype >= 0']:
        raise ValueError('virtual-atom mask semantics changed')
    return dict(charge_sha256=hashlib.sha256(charge_source.encode()).hexdigest(),
        atom_sha256=hashlib.sha256(atom_source.encode()).hexdigest())


def lower_mask_source(source):
    tree=ast.parse(source);fn=tree.body[0]
    if not isinstance(fn,ast.FunctionDef) or fn.name!='_long_range_global':raise ValueError('global charge producer changed')
    reads=[n for n in ast.walk(fn) if isinstance(n,ast.Name) and n.id=='types']
    if len(reads)!=2 or sum(isinstance(n.ctx,ast.Store) for n in reads)!=1:
        raise ValueError('PME types have another reader or writer')
    old='types = torch.as_tensor(atype, dtype=torch.int64, device=device).reshape(1, -1)'
    mask='mask = charge_mask(model, types)'
    if source.count(old)!=1 or source.count(mask)!=1:raise ValueError('global charge mask source changed')
    return source.replace(old,'mask = owned_charge_mask(model, atype)').replace(mask,'')


def owned_global_program(root):
    """Find the single generated callee through scoped pipeline wrappers.

    Original fallback functions are intentionally excluded: only the explicit
    ``compiled`` closure owner may be modified, and ambiguity fails closed.
    """
    seen=set();programs={}
    def visit(function):
        if not inspect.isfunction(function) or id(function) in seen:return
        seen.add(id(function))
        values=inspect.getclosurevars(function).nonlocals
        compiled=values.get('compiled')
        if inspect.isfunction(compiled) and compiled.__name__=='_long_range_global':
            programs[id(compiled)]=compiled
        for value in values.values():
            if inspect.isfunction(value):visit(value)
    visit(root)
    if len(programs)!=1:raise ValueError('one active readonly global PME input program required')
    return next(iter(programs.values()))


class ChargeMaskLease:
    """Freeze CPU types and own one contiguous, exclusion-preserving GPU mask."""
    def __init__(self,evaluator):
        self.ev=evaluator;self.mask=None;self.original_cpu=None;self.original_device=None
        self.exclusions=None;self.active=False
        self.record=dict(calls=0,retired_device_type_bytes=0,owned_mask_bytes=0,
            owned_cpu_snapshot_bytes=0,device_cache_externally_retained=False,restored=False,programs=[],
            head_prime_calls=0,head_prime_type_bytes_sum=0,head_prime_programs=[],
            contract='frozen atom types; original charge/virtual exclusions; readonly owned bool mask; restore device cache after graph retirement')

    def begin(self):
        import numpy as np
        import torch
        from deepmd_lr.nvalchemi import driver
        ev=self.ev
        if (not ev._whole_system or len(ev.devices)!=1 or ev._atype_dev is None or
                ev._atype_dev.device!=ev.home or ev._atype_dev.dtype!=torch.int64 or
                ev._atype_dev.shape!=(ev.n_atoms,) or not ev._atype_dev.is_contiguous()):
            raise ValueError('owned whole-system int64 type cache required')
        # Source inspection is deliberately cold; per-call guards compare only
        # immutable owners and the small exclusion tuple.
        proof=prove_mask_sources(textwrap.dedent(inspect.getsource(driver.charge_mask)),
            textwrap.dedent(inspect.getsource(ev.model.atomic_model.make_atom_mask)))
        cls_source=textwrap.dedent(inspect.getsource(type(ev)))
        if cls_source.count('self._atype_dev')!=2:raise ValueError('device type cache has other evaluator consumers')
        self.mask=driver.charge_mask(ev.model,ev._atype_dev.reshape(1,-1)).contiguous().detach()
        if self.mask.dtype!=torch.bool or self.mask.shape!=(1,ev.n_atoms):raise ValueError('charge mask layout changed')
        self.original_cpu=ev.atype
        snapshot=np.array(ev.atype,dtype=np.int64,copy=True);snapshot.setflags(write=False)
        self.original_device=weakref.ref(ev._atype_dev)
        self.exclusions=tuple(ev.model.charge_fitting.exclude_types)
        self.record.update(mask_source_proof=proof,retired_device_type_bytes=ev._atype_dev.untyped_storage().nbytes(),
            owned_mask_bytes=self.mask.untyped_storage().nbytes(),owned_cpu_snapshot_bytes=snapshot.nbytes)
        ev.atype=snapshot;ev._atype_dev=None;self.active=True
        if self.original_device() is not None:
            self.record['device_cache_externally_retained']=True
            raise ValueError('device type cache is externally retained; retirement is not owned')

    def get_mask(self,model,atype):
        if (not self.active or model is not self.ev.model or atype is not self.ev.atype or
                self.ev.atype.flags.writeable or self.ev._atype_dev is not None or
                tuple(model.charge_fitting.exclude_types)!=self.exclusions):
            raise RuntimeError('frozen charge-mask owner/configuration changed')
        self.record['calls']+=1
        return self.mask

    def head_types(self,evaluator,size):
        import numpy as np
        import torch
        from deepmd.kernels.cuda.graph_fitting import node_tile
        if (not self.active or evaluator is not self.ev or self.ev.atype.flags.writeable
                or self.ev._atype_dev is not None or not 0<size<=min(self.ev.n_atoms,node_tile())):
            raise RuntimeError('bounded cold fitting type owner changed')
        # This temporary exists only for the original cold tile-shape priming;
        # never rebuild a full-N device cache for steady-state inference.
        types=torch.as_tensor(np.array(self.ev.atype[:size],copy=True),device=self.ev.home)
        self.record['head_prime_calls']+=1
        self.record['head_prime_type_bytes_sum']+=types.untyped_storage().nbytes()
        return types

    @contextmanager
    def lower_head_priming(self,output):
        from deepmd_lr.nvalchemi.evaluator import DistributedEvaluator
        original=DistributedEvaluator.__call__
        producer_sha256=prove_head_primer(original)
        source=textwrap.dedent(inspect.getsource(original))
        old='types = self._atype_dev[:size]'
        closure=inspect.getclosurevars(original).nonlocals
        tree=ast.parse(source)
        if (original.__module__!=HEAD_PRIMER_MODULE or original.__name__!='call'
                or source.count(old)!=1 or source.count('self._atype_dev')!=1
                or closure.get('prime_heads') is not True
                or any(isinstance(n,ast.Nonlocal) for n in ast.walk(tree))):
            raise primer_error(original)
        lowered=source.replace(old,'types = owned_head_types(self, size)')
        path=Path(output)/'lr_owned_head_types.py';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(lowered)
        # Closure sets/records retain their original identity; the unchanged
        # primer conditions and original_call execute in the scoped namespace.
        namespace=dict(original.__globals__,**closure,owned_head_types=self.head_types)
        exec(compile(lowered,str(path),'exec'),namespace)
        compiled=namespace[original.__name__]
        self.record['head_prime_programs'].append(dict(path=str(path.resolve()),
            producer_sha256=producer_sha256,
            source_sha256=hashlib.sha256(source.encode()).hexdigest(),
            lowered_sha256=hashlib.sha256(lowered.encode()).hexdigest()))
        DistributedEvaluator.__call__=compiled
        try:yield self.record
        finally:DistributedEvaluator.__call__=original

    @contextmanager
    def lower_global(self,output):
        from deepmd_lr.nvalchemi import driver
        compiled=owned_global_program(driver._long_range_global)
        source=textwrap.dedent(inspect.getsource(compiled));lowered=lower_mask_source(source)
        path=Path(output)/'lr_owned_charge_mask.py';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(lowered)
        if 'owned_charge_mask' in compiled.__globals__:raise ValueError('charge mask namespace already owned')
        namespace=dict(compiled.__globals__,owned_charge_mask=self.get_mask)
        exec(compile(lowered,str(path),'exec'),namespace)
        previous=compiled.__code__;compiled.__globals__['owned_charge_mask']=self.get_mask
        compiled.__code__=namespace[compiled.__name__].__code__
        self.record['programs'].append(dict(path=str(path.resolve()),
            source_sha256=hashlib.sha256(source.encode()).hexdigest(),
            lowered_sha256=hashlib.sha256(lowered.encode()).hexdigest()))
        try:yield self.record
        finally:
            compiled.__code__=previous;compiled.__globals__.pop('owned_charge_mask',None)

    def restore(self):
        if not self.active:
            self.mask=None;return
        if self.ev._partitions is not None:raise RuntimeError('device type cache restoration precedes graph retirement')
        import torch
        ev=self.ev;original=self.original_device()
        ev.atype=self.original_cpu
        # Drop the mask and all generated-code owners before allocating types.
        self.mask=None
        ev._atype_dev=original if original is not None else torch.as_tensor(ev.atype,device=ev.home)
        self.active=False;self.record['restored']=True
