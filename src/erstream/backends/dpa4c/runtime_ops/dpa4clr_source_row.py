# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Private source-only CSR payload for the guarded compressed executor.

Destinations remain the CSR row owners. This representation is deliberately not
a general NeighborGraph: callers needing explicit destination IDs must reject
it before activation. Pair vectors and periodic-image arithmetic are unchanged.
"""
import ast
from contextlib import contextmanager
import hashlib


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError('source-row producer contract changed: ' + old)
    return source.replace(old, new)


def lower_producer(source):
    source = once(source,
        'self.edge_index = torch.zeros((2, cap), dtype=torch.int32, device=dev)',
        'self.edge_index = torch.zeros((1, cap), dtype=torch.int32, device=dev)')
    source = once(source,
        'self._wp_dst = wp.from_torch(\n            self.edge_index[1], dtype=wp.int32, requires_grad=False\n        )',
        'self._wp_dst = None  # Destination is implicit in canonical CSR.')
    source = once(source, '        dst[e] = wp.int32(0)',
        '        # No retained destination row in this private inference ABI.')
    return source


def lower_query(source):
    class RemoveDestination(ast.NodeTransformer):
        def visit_Assign(self, node):
            target = node.targets[0] if len(node.targets) == 1 else None
            if (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                    and target.value.id == 'edge_dst'):
                self.removed += 1
                return None
            return self.generic_visit(node)
    lowering = RemoveDestination()
    lowering.removed = 0
    tree = lowering.visit(ast.parse(source))
    if lowering.removed != 2:
        raise ValueError('expected two symmetric destination stores')
    return ast.unparse(ast.fix_missing_locations(tree)) + '\n'


@contextmanager
def source_row_payload():
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_direct_csr as direct
    old_producer, old_query = direct.lower_producer, direct.generate_kernel
    record = dict(producers=0, query_programs=0, programs=[],
        representation='one-int32-source-row; destination-owned-by-int64-CSR',
        removed_bytes_per_allocated_edge_slot=4,
        geometry='unchanged FP64 image construction and FP32 vector storage')
    def producer(source):
        generated = lower_producer(old_producer(source))
        record['producers'] += 1
        record['programs'].append(hashlib.sha256(generated.encode()).hexdigest())
        return generated
    def query(source):
        generated = lower_query(old_query(source))
        record['query_programs'] += 1
        record['programs'].append(hashlib.sha256(generated.encode()).hexdigest())
        return generated
    direct.lower_producer, direct.generate_kernel = producer, query
    try:
        yield record
    finally:
        direct.lower_producer, direct.generate_kernel = old_producer, old_query
