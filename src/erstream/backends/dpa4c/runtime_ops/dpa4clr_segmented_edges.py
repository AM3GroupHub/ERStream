# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Experimental segmented Warp views of unchanged INT32 edge storage.

Global CSR offsets remain INT64. Each Warp array dimension and local array
index fits INT32, while the contiguous Torch/native payload stays flat.
This is a distinct private inference ABI, not a relaxation of the old guard.
"""
import ast
from contextlib import contextmanager
import hashlib
import importlib.util
from pathlib import Path
import sys

SEGMENT_BITS = 20
SEGMENT_WIDTH = 1 << SEGMENT_BITS
EDGE_LIMIT = 1 << 40
LAYOUT = 'canonical-int32-segmented-edges-v1'


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError('segmented-edge source contract changed: ' + old)
    return source.replace(old, new)


def rounded_capacity(capacity):
    if type(capacity) is not int or not 0 <= capacity < EDGE_LIMIT:
        raise ValueError('segmented-edge capacity outside audited range')
    rounded = ((max(capacity, 2) + SEGMENT_WIDTH - 1) // SEGMENT_WIDTH) * SEGMENT_WIDTH
    if rounded >= EDGE_LIMIT:
        raise ValueError('rounded segmented-edge capacity outside audited range')
    return rounded


def lower_producer(source):
    signature = '    def _allocate_edges(self, capacity: int) -> None:\n'
    guard = ('        if int(capacity) >= 2**31:\n'
             '            from erstream.backends.dpa4c.lr_inference_executor import UnsupportedPlan\n'
             '            raise UnsupportedPlan("INT32 query capacity must be below 2**31 edge slots")\n')
    source = once(source, guard, '')
    source = once(source, signature, signature +
        '        from erstream.backends.dpa4c.runtime_ops.dpa4clr_segmented_edges import rounded_capacity, edge_view\n'
        '        if int(capacity) >= 2**40 or self.n_node >= 2**31:\n'
        '            from erstream.backends.dpa4c.lr_inference_executor import UnsupportedPlan\n'
        '            raise UnsupportedPlan("segmented edge capacity or INT32 node limit exceeded")\n')
    source = once(source, 'self.capacity = max(int(capacity), 2)',
        'self.capacity = rounded_capacity(int(capacity))\n        self._segmented_edges = True')
    source = once(source, 'if cap >= 2**31 or self.n_node >= 2**31:', 'if self.n_node >= 2**31:')
    source = once(source, 'int32 graph requires capacity and node count below 2**31',
        'segmented graph requires node count below 2**31')
    source = once(source, 'self._wp_src = wp.from_torch(\n'
        '            self.edge_index[0], dtype=wp.int32, requires_grad=False\n        )',
        'self._wp_src = edge_view(self.edge_index[0], wp.int32, return_ctype=False)')
    start = source.index('def _clear_guards(')
    end = source.index('\ndef _round_up(', start)
    clear = source[start:end]
    clear = once(clear, 'src: wp.array(dtype=wp.int32)', 'src: wp.array2d(dtype=wp.int32)')
    clear = once(clear, 'cap: wp.int32', 'cap: wp.int64')
    clear = once(clear, 'src[e] = wp.int32(0)',
        'src[wp.int32(e >> wp.int64(20)), wp.int32(e & wp.int64(1048575))] = wp.int32(0)')
    return source[:start] + clear + source[end:]


def lower_query(source):
    tree = ast.parse(source)
    kernels = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == '_direct_csr_kernel']
    if len(kernels) != 1:
        raise ValueError('unique direct CSR kernel required')
    kernel = kernels[0]
    annotations = dict(edge_src='wp.array2d(dtype=wp.int32)', edge_packets='wp.array2d(dtype=wp.int32)',
                       capacity='wp.int64')
    counts = dict.fromkeys(annotations, 0)
    for argument in kernel.args.args:
        if argument.arg in annotations:
            old = ast.unparse(argument.annotation)
            expected = 'wp.int32' if argument.arg == 'capacity' else 'wp.array(dtype=wp.int32)'
            if old != expected:
                raise ValueError('query annotation ABI changed: ' + argument.arg)
            argument.annotation = ast.parse(annotations[argument.arg], mode='eval').body
            counts[argument.arg] += 1
    if set(counts.values()) != {1}:
        raise ValueError('segmented query arguments missing')
    stores = dict(edge_src=0, edge_packets=0)
    class Accesses(ast.NodeTransformer):
        def visit_Subscript(self, node):
            if isinstance(node.value, ast.Name) and node.value.id in stores:
                if ast.unparse(node.slice) != 'e':
                    raise ValueError('unaudited global edge access')
                stores[node.value.id] += 1
                node.slice = ast.parse('(wp.int32(e >> wp.int64(20)), wp.int32(e & wp.int64(1048575)))', mode='eval').body
            return self.generic_visit(node)
    Accesses().visit(kernel)
    if stores != dict(edge_src=2, edge_packets=2):
        raise ValueError('two-endpoint query stores changed')
    return ast.unparse(ast.fix_missing_locations(tree)) + '\n'


def packet_program(source):
    source = once(source, 'import warp as wp\n',
        'import warp as wp\nfrom erstream.backends.dpa4c.runtime_ops.dpa4clr_segmented_edges import edge_view, lower_query as segmented_query\n')
    source = once(source, 'sources:wp.array(dtype=wp.int32),packets:wp.array(dtype=wp.int32)',
        'sources:wp.array2d(dtype=wp.int32),packets:wp.array2d(dtype=wp.int32)')
    source = once(source, 'packet=packets[edge]',
        'packet=packets[wp.int32(edge >> wp.int64(20)),wp.int32(edge & wp.int64(1048575))]')
    source = once(source, 'positions[sources[edge]]',
        'positions[sources[wp.int32(edge >> wp.int64(20)),wp.int32(edge & wp.int64(1048575))]]')
    source = once(source, 'direct.generate_kernel=lambda source:lower_packets(original_generate(source))',
        'direct.generate_kernel=lambda source:segmented_query(lower_packets(original_generate(source)))')
    source = once(source, 'wp.from_torch(nlist._image_packets,dtype=wp.int32,requires_grad=False,return_ctype=True)',
        'edge_view(nlist._image_packets,wp.int32)')
    return once(source, 'view(nlist.edge_index[0],wp.int32),view(nlist._image_packets,wp.int32)',
        'edge_view(nlist.edge_index[0],wp.int32),edge_view(nlist._image_packets,wp.int32)')


def edge_view(tensor, dtype, *, return_ctype=True):
    import torch
    import warp as wp
    if (tensor.dtype != torch.int32 or tensor.ndim != 1 or not tensor.is_contiguous()
            or tensor.numel() % SEGMENT_WIDTH or tensor.numel() >= EDGE_LIMIT):
        raise ValueError('contiguous padded INT32 edge payload required')
    return wp.from_torch(tensor.reshape(-1, SEGMENT_WIDTH), dtype=dtype,
                         requires_grad=False, return_ctype=return_ctype)


@contextmanager
def segmented_edge_arrays(output):
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_graph_layout as layout
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_lane_periodic_packets as packets
    from erstream.backends.dpa4c.runtime_ops import sto_minimal_graph as minimal
    original_layout = layout.canonical_identity_elision
    original_query, original_tiles = packets.packet_query, packets.regenerated_vector_tiles
    parent = Path(packets.__file__)
    program = packet_program(parent.read_text())
    digest = hashlib.sha256(program.encode()).hexdigest()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    path = output / 'segmented_packets.py'
    path.write_text(program)
    name = 'erstream.backends.dpa4c.runtime_ops._generated_segmented_packets_' + digest[:20]
    derived = sys.modules.get(name)
    if derived is None:
        spec = importlib.util.spec_from_file_location(name, path)
        derived = importlib.util.module_from_spec(spec)
        sys.modules[name] = derived
        try:
            spec.loader.exec_module(derived)
        except BaseException:
            sys.modules.pop(name, None)
            raise
    else:
        assert hashlib.sha256(Path(derived.__file__).read_bytes()).hexdigest() == digest
    record = dict(producer_programs=[], packet_program_sha256=digest,
        packet_program_path=str(path.resolve()), packet_parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),
        segment_width=SEGMENT_WIDTH, edge_slot_limit_exclusive=EDGE_LIMIT,
        contract='Flat contiguous INT32 source IDs/images; zero-copy 2D Warp views, '
                 'INT64 global offsets/capacity, INT32 segment/local indices. '
                 'Capacity is rounded to whole segments; node/image/degree guards retained.')

    @contextmanager
    def context():
        with original_layout() as state:
            previous = minimal.narrow_edge_indices
            def producer(source):
                result = lower_producer(previous(source))
                record['producer_programs'].append(hashlib.sha256(result.encode()).hexdigest())
                return result
            minimal.narrow_edge_indices = producer
            try:
                yield state
            finally:
                minimal.narrow_edge_indices = previous
    layout.canonical_identity_elision = context
    packets.packet_query, packets.regenerated_vector_tiles = derived.packet_query, derived.regenerated_vector_tiles
    try:
        yield record
    finally:
        layout.canonical_identity_elision = original_layout
        packets.packet_query, packets.regenerated_vector_tiles = original_query, original_tiles
