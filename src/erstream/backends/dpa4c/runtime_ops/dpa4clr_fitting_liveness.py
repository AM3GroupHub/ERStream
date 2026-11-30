# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Release fitting activations after their last reads; preserve GEMM schedule."""
import ast
from contextlib import contextmanager
import hashlib


def lower_source(source):
    tree=ast.parse(source);function=tree.body[0]
    loops=[n for n in ast.walk(function) if isinstance(n,ast.For) and ast.unparse(n.target)=='start']
    if len(loops)!=1:raise ValueError('unknown fitting batch loop')
    body=loops[0].body
    reverse=[(i,n) for i,n in enumerate(body) if isinstance(n,ast.For) and ast.unparse(n.target)=='(w, b, res, pre, wt)']
    if len(reverse)!=1:raise ValueError('unknown fitting reverse loop')
    index,loop=reverse[0]
    expected='reversed(list(zip(net.weights, net.biases, net.residuals, pres, transposes, strict=True)))'
    if ast.unparse(loop.iter)!=expected:raise ValueError('fitting reverse ownership changed')
    if not isinstance(body[index-1],ast.Expr) or not ast.unparse(body[index-1]).startswith('_head['):
        raise ValueError('fitting output final reader changed')
    if any(isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load) and n.id in ('cur','out') for statement in body[index:] for n in ast.walk(statement)):
        raise ValueError('fitting output has another reader')
    if ast.unparse(loop.body[-1])!='dh = dx':raise ValueError('fitting gradient lifetime changed')
    if any(isinstance(n,ast.Name) and n.id=='pres' for statement in loop.body for n in ast.walk(statement)):
        raise ValueError('unknown activation list reader')
    header=ast.parse('''if len(transposes) != len(net.weights):
    raise ValueError('fitting transpose count changed')
del cur, out''').body
    loop.target=ast.Name(id='layer',ctx=ast.Store());loop.iter=ast.parse('range(len(net.weights)-1, -1, -1)',mode='eval').body
    selections=ast.parse('''w, b, res, wt = net.weights[layer], net.biases[layer], net.residuals[layer], transposes[layer]
pre = pres.pop()''').body
    loop.body=selections+loop.body+ast.parse('del pre').body
    body[index:index]=header;ast.fix_missing_locations(tree)
    return ast.unparse(tree)+'\n'


@contextmanager
def fitting_workspace_liveness():
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_fitting_subtile as parent
    previous=parent.lower_source
    record=dict(programs=[],contract='Unchanged tiles and GEMMs; last head output released; reverse consumes and releases preactivations one layer at a time')
    def lower(source,tile=16384):
        original=previous(source,tile);lowered=lower_source(original)
        record['programs'].append(dict(parent_sha256=hashlib.sha256(original.encode()).hexdigest(),lowered_sha256=hashlib.sha256(lowered.encode()).hexdigest()))
        return lowered
    parent.lower_source=lower
    try:yield record
    finally:parent.lower_source=previous
