# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Elide a dead edge-image copy in compressed whole-system inference.

The neighbor matrix retains its periodic image shifts. The packing kernel uses
those exact integer shifts to form each pair vector, then discards them. The
additional E-by-3 copy has no reader on this executor's non-autograd graph path.
"""
from contextlib import contextmanager
from ..config import resolve_config


def narrow_edge_indices(source):
    """Lower identifiers to signed int32, retaining all CSR offsets as int64."""
    for name in ('_fill_edges', '_clear_guards'):
        start = source.index(f'def {name}(')
        end = source.index('\n\n', source.index('\n):', start))
        # Include the complete kernel body, stopping at the next top-level item.
        import re
        match = re.search(r'\n(?:@wp\.kernel|def |class )', source[end:])
        assert match is not None, name
        end += match.start()
        block = source[start:end]
        for old, new in (
            ('src: wp.array(dtype=wp.int64)', 'src: wp.array(dtype=wp.int32)'),
            ('dst: wp.array(dtype=wp.int64)', 'dst: wp.array(dtype=wp.int32)'),
            ('src[e] = wp.int64(', 'src[e] = wp.int32('),
            ('dst[e] = wp.int64(', 'dst[e] = wp.int32('),
        ):
            assert block.count(old) == 1, (name, old)
            block = block.replace(old, new)
        source = source[:start] + block + source[end:]
    changes = {
        '        cap, dev = self.capacity, self.device':
            '        cap, dev = self.capacity, self.device\n'
            '        if cap >= 2**31 or self.n_node >= 2**31:\n'
            '            raise OverflowError("int32 graph requires capacity and node count below 2**31")',
        'self.edge_index = torch.zeros((2, cap), dtype=torch.int64, device=dev)':
            'self.edge_index = torch.zeros((2, cap), dtype=torch.int32, device=dev)',
        'self.destination_order = torch.arange(cap, dtype=torch.int64, device=dev)':
            'self.destination_order = torch.arange(cap, dtype=torch.int32, device=dev)',
        'self.edge_index[0], dtype=wp.int64, requires_grad=False':
            'self.edge_index[0], dtype=wp.int32, requires_grad=False',
        'self.edge_index[1], dtype=wp.int64, requires_grad=False':
            'self.edge_index[1], dtype=wp.int32, requires_grad=False',
    }
    for old, new in changes.items():
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    return source


@contextmanager
def discard_edge_shift_copy(*, index32=False, config=None):
    owner_config = resolve_config(config)
    from erstream.backends.dpa4c.runtime_ops import sto_destination_graph
    original = sto_destination_graph.generate

    def generate(path, *, config=None):
        selected = owner_config if config is None else resolve_config(config)
        if selected != owner_config:
            raise ValueError('neighbor source-generation config changed inside scope')
        source = original(path, config=selected)
        edits = {
            'self.edge_shift = torch.zeros((cap, 3), dtype=torch.int32, device=dev)':
                'self.edge_shift = torch.zeros((1, 3), dtype=torch.int32, device=dev)',
            '    edge_shift[e] = s':
                '    # The periodic image has already contributed to v; no later consumer.',
            '        shifts[e] = wp.vec3i(0, 0, 0)':
                '        # No retained edge-shift storage in the planned inference graph.',
            '        x = node_coord.reshape(-1, 3)':
                '        raise ValueError("Planned graph does not retain shifts for differentiable edge reconstruction")\n        x = node_coord.reshape(-1, 3)',
        }
        for old, new in edits.items():
            assert source.count(old) == 1, old
            source = source.replace(old, new)
        return narrow_edge_indices(source) if index32 else source

    sto_destination_graph.generate = generate
    try:
        yield dict(elided="E x 3 int32 edge-image copy", bytes_per_edge=12,
                   index_dtype="int32" if index32 else "int64",
                   index_savings_bytes_per_edge=12 if index32 else 0,
                   row_pointer_dtype="int64",
                   retained="neighbor matrix shifts and unchanged FP32 pair-vector construction",
                   guard="differentiable edge reconstruction is rejected")
    finally:
        sto_destination_graph.generate = original
