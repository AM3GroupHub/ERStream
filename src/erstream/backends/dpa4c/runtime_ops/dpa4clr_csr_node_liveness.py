# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Elide dead canonical-node metadata after direct-CSR source specialization.

Full-system traversal obtains centers from the existing cell list. The target
identity arrays, their int64 copy and the partial-row count workspace have no
reader in the specialized producer. An AST read audit fails closed on evolution.
"""
import ast
from contextlib import contextmanager
import hashlib

FIELDS = ('_targets', '_targets_long', '_node_counts', '_wp_centre')


def lower_source(source):
    start = source.index('        if targets is not None:')
    end = source.index('        self._density = density', start)
    expected = """        if targets is not None:
            if targets.dtype != torch.int32 or targets.device != self.device:
                raise ValueError("targets must be an int32 tensor on the list's device")
            self._targets = targets.contiguous()
            self._identity = False
        else:
            self._targets = torch.arange(
                self.n_node, dtype=torch.int32, device=self.device
            )
            self._identity = True
        self.rows = int(self._targets.shape[0])
        self._targets_long = self._targets.to(torch.int64)
"""
    if source[start:end] != expected:
        raise ValueError('canonical target constructor contract changed')
    source = source[:start] + '''        if targets is not None:
            raise ValueError("Direct CSR node elision requires implicit whole-system targets")
        self._targets = self._targets_long = None
        self._identity = True
        self.rows = self.n_node
''' + source[end:]
    replacements = {
        'self._node_counts = torch.zeros(n, dtype=torch.int32, device=dev)': 'self._node_counts = None',
        '''        self._wp_centre = wp.from_torch(
            self._targets, dtype=wp.int32, requires_grad=False
        )''': '        self._wp_centre = None',
    }
    for old, new in replacements.items():
        if source.count(old) != 1: raise ValueError('canonical node allocation contract changed')
        source = source.replace(old, new)
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'GpuNeighborList')
    loads = [n.attr for n in ast.walk(cls) if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Load)
             and isinstance(n.value, ast.Name) and n.value.id == 'self' and n.attr in FIELDS]
    dynamic = [n for n in ast.walk(cls) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
               and n.func.id in ('getattr', 'vars') and n.args and isinstance(n.args[0], ast.Name) and n.args[0].id == 'self']
    if dynamic or any(isinstance(n, ast.Attribute) and n.attr == '__dict__' for n in ast.walk(cls)):
        raise ValueError('dynamic producer metadata access is unsupported')
    if loads: raise ValueError('elided canonical node metadata still has readers: ' + repr(loads))
    if 'count_only=False' not in source or 'self._counts.copy_(self.num_neighbors)' not in source:
        raise ValueError('direct CSR producer required')
    return source


@contextmanager
def dead_node_metadata():
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_direct_csr as parent
    previous = parent.lower_producer
    record = dict(generated=[], fields=list(FIELDS), bytes_per_node=16,
                  contract='No loads of omitted fields in specialized producer; implicit whole-system targets only; existing direct CSR kernels unchanged')
    def lower(source):
        base = previous(source); lowered = lower_source(base)
        record['generated'].append(dict(parent_sha256=hashlib.sha256(base.encode()).hexdigest(),
                                       lowered_sha256=hashlib.sha256(lowered.encode()).hexdigest()))
        return lowered
    parent.lower_producer = lower
    try: yield record
    finally: parent.lower_producer = previous
