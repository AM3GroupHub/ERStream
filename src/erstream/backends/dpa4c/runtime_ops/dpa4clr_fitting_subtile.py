# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Lower only the inner Tensor Core fitting/VJP batch, preserving outer graph tiles."""
from contextlib import contextmanager
import hashlib
import inspect
import textwrap


def lower_source(source, tile=16384):
    if tile != 16384:
        raise ValueError('unqualified fitting subtile')
    loop='for start in range(0, len(descriptor), node_tile()):'
    view='x = descriptor[start : start + node_tile()]'
    if source.count(loop)!=1 or source.count(view)!=1:
        raise ValueError('fitting batch-loop contract changed')
    return source.replace(loop,f'for start in range(0, len(descriptor), {tile}):').replace(view,f'x = descriptor[start : start + {tile}]')


@contextmanager
def fitting_subtiles(tile=16384):
    from erstream.backends.dpa4c.runtime_ops import sto_tensor_fitting_v2 as fitting
    previous=fitting.energy_gradient
    source=textwrap.dedent(inspect.getsource(previous));lowered=lower_source(source,tile)
    namespace=dict(previous.__globals__)
    exec(compile(lowered,'<resource-budgeted-fitting-subtile>','exec'),namespace)
    function=namespace['energy_gradient']
    record=dict(tile_nodes=tile,calls=0,subtiles=0,source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                lowered_sha256=hashlib.sha256(lowered.encode()).hexdigest(),
                contract='Identical GEMM/activation/VJP operations; disjoint descriptor views donated in place; no concatenation')
    def run(fit,descriptor,*args,**kwargs):
        record['calls']+=1;record['subtiles']+=(len(descriptor)+tile-1)//tile
        return function(fit,descriptor,*args,**kwargs)
    fitting.energy_gradient=run
    try:yield record
    finally:fitting.energy_gradient=previous
