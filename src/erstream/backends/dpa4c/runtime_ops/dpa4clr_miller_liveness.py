# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Retire derived full-grid Miller indices after reciprocal vectors are produced."""
import ast
from contextlib import contextmanager
import hashlib
import inspect
import textwrap
import types


def lower_source(source):
    tree=ast.parse(source);function=tree.body[0]
    if function.name!='_k_vectors_for' or len(function.body)<3:raise ValueError('unknown reciprocal grid producer')
    expected='return (k_vectors, k_squared.clamp(min=1e-12))'
    if ast.unparse(function.body[-1])!=expected:raise ValueError('reciprocal output/floor changed')
    if ast.unparse(function.body[-2])!='k_squared = (k_vectors * k_vectors).sum(-1)':raise ValueError('reciprocal square calculation changed')
    if ast.unparse(function.body[-3])!='k_vectors = grid @ reciprocal.transpose(0, 1)':raise ValueError('Miller final reader changed')
    cache=[n for n in ast.walk(function) if isinstance(n,ast.Call) and ast.unparse(n.func)=='self.__dict__.setdefault']
    if len(cache)!=1 or ast.unparse(cache[0])!="self.__dict__.setdefault('_miller_cache', {})":raise ValueError('Miller cache ownership changed')
    function.body[-1:-1]=ast.parse('del grid\ncache.pop(key, None)').body
    ast.fix_missing_locations(tree);return ast.unparse(tree)+'\n'


def audit_module(source):
    tree=ast.parse(source)
    owners=[n for n in ast.walk(tree) if isinstance(n,ast.Constant) and n.value=='_miller_cache']
    attributes=[n for n in ast.walk(tree) if isinstance(n,ast.Attribute) and n.attr=='_miller_cache']
    if len(owners)!=1 or attributes:raise ValueError('Miller cache has additional readers or aliases')
    return hashlib.sha256(source.encode()).hexdigest()


@contextmanager
def retired_miller_cache(term):
    import torch
    original=term._k_vectors_for;source=textwrap.dedent(inspect.getsource(original));lowered=lower_source(source)
    module=inspect.getmodule(original);module_source=inspect.getsource(module);audit=audit_module(module_source)
    if term.method!='pme':raise ValueError('Miller retirement requires native PME')
    namespace=dict(original.__func__.__globals__);exec(compile(lowered,'<retired-miller-grid>','exec'),namespace)
    generated=namespace['_k_vectors_for']
    record=dict(calls=0,retired_entries=0,retired_payload_bytes=0,source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        lowered_sha256=hashlib.sha256(lowered.encode()).hexdigest(),module_sha256=audit,
        contract='Identical Miller frequencies, reciprocal inverse/matmul, k-square and floor; derived grid retired after final reader; native reciprocal outputs retained')
    def retire():
        cache=term.__dict__.get('_miller_cache',{})
        if not isinstance(cache,dict):raise ValueError('unknown Miller cache container')
        cached=term._k_cache
        for key,value in list(cache.items()):
            mesh,device,dtype=key
            expected=(*mesh[:2],mesh[2]//2+1,3)
            if not isinstance(value,torch.Tensor) or tuple(value.shape)!=expected or str(value.device)!=device or value.dtype!=dtype or value.requires_grad:
                raise ValueError('unknown retained Miller grid')
            if cached is not None and any(x.untyped_storage().data_ptr()==value.untyped_storage().data_ptr() for x in cached):raise ValueError('Miller grid aliases retained reciprocal outputs')
            record['retired_entries']+=1;record['retired_payload_bytes']+=value.numel()*value.element_size();cache.pop(key)
    retire()
    sentinel=object();previous=term.__dict__.get('_k_vectors_for',sentinel)
    def run(self,cell):
        if cell.requires_grad:raise ValueError('Miller retirement requires detached fixed-inference cell')
        result=generated(self,cell);record['calls']+=1
        assert not self.__dict__.get('_miller_cache'), 'retired grid remains cached'
        return result
    term.__dict__['_k_vectors_for']=types.MethodType(run,term)
    try:yield record
    finally:
        if previous is sentinel:term.__dict__.pop('_k_vectors_for',None)
        else:term.__dict__['_k_vectors_for']=previous
