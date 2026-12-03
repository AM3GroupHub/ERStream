# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Compile full symmetric cell queries directly into canonical CSR edges.

Two traversals preserve upstream cutoff/image arithmetic and original IDs.
Counts establish row offsets before the second traversal; only explicit CSR
outputs enter the new kernel ABI. No dense matrix or hidden tensor aliasing.
"""
import ast
from contextlib import contextmanager
import hashlib
import importlib.util
from pathlib import Path
import sys

ACTIVE = None
FLAGS = dict(BATCHED=False, SELECTIVE=False, PARTIAL=False, HALF_FILL=False,
             ATOM_CENTRIC_DIRECT=True, SYMMETRIC_FULL_FILL=True)


def constant(node):
    if isinstance(node, ast.Name) and node.id in FLAGS: return FLAGS[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        value = constant(node.operand)
        return None if value is None else not value
    if isinstance(node, ast.BoolOp):
        values = [constant(n) for n in node.values]
        if isinstance(node.op, ast.And) and False in values: return False
        if isinstance(node.op, ast.Or) and True in values: return True
        if any(v is None for v in values): return None
        return all(values) if isinstance(node.op, ast.And) else any(values)
    return None


class Specialize(ast.NodeTransformer):
    def visit_If(self, node):
        value = constant(node.test)
        if value is not None:
            result = []
            for item in node.body if value else node.orelse:
                lowered = self.visit(item)
                if isinstance(lowered, list): result.extend(lowered)
                elif lowered is not None: result.append(lowered)
            return result
        if isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.Name) and node.test.left.id in ('pos_i', 'pos_j'):
            if ast.unparse(node.test.comparators[0]) != 'max_neighbors':
                raise ValueError('symmetric query write guard changed')
            node.test = ast.parse('not COUNT_ONLY', mode='eval').body
        return self.generic_visit(node)

    def visit_Assign(self, node):
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == 'max_neighbors': return None
            if node.targets[0].id == 'atom_idx' and ast.unparse(node.value) == 'row':
                node.value = ast.parse('cell_atom_list[row]', mode='eval').body
        return self.generic_visit(node)

    def visit_Expr(self, node):
        call = node.value
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != 'store_neighbor':
            return self.generic_visit(node)
        if len(call.args) != 14: raise ValueError('upstream store signature changed')
        center, slot, _, source, shift = map(ast.unparse, call.args[:5])
        return ast.parse(f'''e = row_ptr[{center}] + wp.int64({slot})
if {slot} >= expected_counts[{center}] or e >= wp.int64(capacity):
    wp.atomic_max(status, 1, wp.int64(1))
else:
    image = {shift}
    sh = wp.vec3d(wp.float64(image[0]), wp.float64(image[1]), wp.float64(image[2]))
    v = raw_positions[{source}] - raw_positions[{center}] + wp.transpose(cell[0]) * sh
    edge_src[e] = {source}
    edge_dst[e] = {center}
    edge_vectors[e] = wp.vec3f(wp.float32(v[0]), wp.float32(v[1]), wp.float32(v[2]))
''').body


def generate_kernel(source):
    tree = ast.parse(source)
    factory = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_make_atom_centric_kernel')
    kernel = next(n for n in factory.body if isinstance(n, ast.FunctionDef) and n.name == '_kernel')
    if 'distance_sq < cutoff_distance_sq' not in ast.unparse(kernel):
        raise ValueError('upstream cutoff contract changed')
    kernel = Specialize().visit(kernel)
    if any(isinstance(n, ast.Name) and n.id in FLAGS for n in ast.walk(kernel)):
        raise ValueError('unsupported static query flag survived specialization')
    kernel.body = kernel.body[1:]  # upstream docstring describes the old matrix ABI
    kernel.name = '_direct_csr_kernel'
    signature = '''def stub(
    positions: wp.array(dtype=wp.vec3d), atom_periodic_shifts: wp.array(dtype=wp.vec3i),
    cell: wp.array(dtype=wp.mat33d), pbc_single: wp.array(dtype=wp.bool), cutoff: wp.float64,
    cells_per_dimension_single: wp.array(dtype=wp.int32), neighbor_search_radius_single: wp.array(dtype=wp.int32),
    atom_to_cell_mapping: wp.array(dtype=wp.vec3i), atoms_per_cell_count: wp.array(dtype=wp.int32),
    cell_atom_start_indices: wp.array(dtype=wp.int32), cell_atom_list: wp.array(dtype=wp.int32),
    num_neighbors: wp.array(dtype=wp.int32), raw_positions: wp.array(dtype=wp.vec3d),
    row_ptr: wp.array(dtype=wp.int64), expected_counts: wp.array(dtype=wp.int32),
    edge_src: wp.array(dtype=wp.int32), edge_dst: wp.array(dtype=wp.int32),
    edge_vectors: wp.array(dtype=wp.vec3f), status: wp.array(dtype=wp.int64), capacity: wp.int32,
): pass'''
    kernel.args = ast.parse(signature).body[0].args
    kernel.returns = None
    ast.fix_missing_locations(kernel)
    text = ast.unparse(kernel)
    if any(name in text for name in ('neighbor_matrix', 'store_neighbor', 'sorted_positions', 'batch_idx')):
        raise ValueError('unsupported input survived CSR specialization')
    if text.count('wp.atomic_add(num_neighbors,') != 2 or text.count('edge_vectors[e] =') != 2:
        raise ValueError('symmetric two-endpoint query contract changed')
    return source + '\n\n@lru_cache(maxsize=None)\ndef make_direct_csr_kernel(count_only: bool):\n    COUNT_ONLY = wp.constant(bool(count_only))\n' + '\n'.join('    ' + line for line in text.splitlines()) + '\n    return set_fn_name(_direct_csr_kernel, "_direct_csr_count" if count_only else "_direct_csr_fill")\n'


def launch(nlist, pos, box, *, raw=None, count_only=True):
    import torch
    import warp as wp
    if ACTIVE is None: raise RuntimeError('direct CSR requires active compiler lowering')
    if not nlist._identity or nlist.float64_vectors or nlist.source_order is not None:
        raise ValueError('direct CSR requires canonical destination-only FP32 inference')
    if pos.dtype != torch.float64 or not pos.is_contiguous(): raise ValueError('query positions must be contiguous FP64')
    def view(tensor, dtype):
        return wp.from_torch(tensor, dtype=dtype, requires_grad=False, return_ctype=True)
    # allocate_cell_list returns these seven cache arrays in the producer's ABI.
    cpd, radius, images, mapping, counts, starts, ids = nlist._cache
    nlist.num_neighbors.zero_()
    inputs = [view(pos, wp.vec3d), view(images, wp.vec3i), view(box, wp.mat33d), view(nlist._pbc, wp.bool), float(nlist.rcut),
              view(cpd, wp.int32), view(radius, wp.int32), view(mapping, wp.vec3i), view(counts, wp.int32),
              view(starts, wp.int32), view(ids, wp.int32), view(nlist.num_neighbors, wp.int32),
              view(pos if raw is None else raw, wp.vec3d), nlist._wp_row_ptr, view(nlist._counts, wp.int32),
              None if count_only else nlist._wp_src, None if count_only else nlist._wp_dst,
              None if count_only else nlist._wp_evec, nlist._wp_status, int(nlist.capacity)]
    wp.launch(ACTIVE['module'].make_direct_csr_kernel(count_only), dim=nlist.n_node, inputs=inputs, device=str(nlist.device))
    ACTIVE['record']['count_calls' if count_only else 'fill_calls'] += 1


def lower_producer(source):
    if 'self.source_order = None' not in source or 'self.edge_shift = torch.zeros((1, 3)' not in source:
        raise ValueError('requires minimal destination-only graph')
    def replace_method(name, body):
        nonlocal source
        start = source.index('    def ' + name + '(')
        next_method = source.find('\n    def ', start + 1)
        next_property = source.find('\n    @property', start + 1)
        end = min(i for i in (next_method, next_property) if i != -1)
        source = source[:start] + body + source[end:]
    replace_method('_allocate_matrix', '''    def _allocate_matrix(self, max_neighbors: int) -> None:
        raise ValueError("Direct CSR has no dense matrix allocation")
''')
    replace_method('_query', '''    def _query(self, pos: torch.Tensor, box: torch.Tensor) -> None:
        from erstream.backends.dpa4c.runtime_ops.dpa4clr_direct_csr import launch
        if self._cell_changed:
            raise ValueError("Direct CSR requires a fixed cell")
        with _torch_stream_scope(self.device):
            build_cell_list(pos, self.rcut, box, self._pbc, *self._cache)
            launch(self, pos, box, count_only=True)
''')
    replace_method('_size_from_first_search', '''    def _size_from_first_search(self, pos: torch.Tensor, box: torch.Tensor) -> None:
        self._estimate(box)
        self._allocate_nodes()
        self.source_order = None
        self.neighbor_matrix = self.neighbor_matrix_shifts = None
        self._wp_nbr = self._wp_shifts = None
        self.num_neighbors = torch.zeros(self.rows, dtype=torch.int32, device=self.device)
        self._counts = torch.zeros(self.rows, dtype=torch.int32, device=self.device)
        self._query(pos, box)
        n_edges = int(self.num_neighbors.sum())
        self._allocate_edges(_round_up(1.15 * n_edges, 64, 64) + 2)
        self._sized = True
''')
    replace_method('grow', '''    def grow(self) -> None:
        flags = self.status.tolist()
        if flags[STATUS_MATRIX_OVERFLOW]:
            raise RuntimeError("Direct CSR unexpectedly reported matrix overflow")
        if flags[STATUS_EDGE_OVERFLOW]:
            self._allocate_edges(_round_up(1.25 * self.capacity, 64, 64))
        self.resizes += 1
''')
    start = source.index('        self._destination_rows()', source.index('    def search('))
    end = source.index('        mark("source")', start)
    source = source[:start] + '''        self._counts.copy_(self.num_neighbors)
        torch.cumsum(self._counts, 0, dtype=torch.int64, out=self.destination_row_ptr[1:])
        mark("rows")
        from erstream.backends.dpa4c.runtime_ops.dpa4clr_direct_csr import launch
        with _torch_stream_scope(self.device):
            launch(self, pos, box, raw=x, count_only=False)
            mark("fill")
            wp.launch(_clear_guards, dim=2,
                inputs=[self._wp_src, self._wp_dst, self._wp_eshift,
                        self._wp_evec, self._wp_evec64, int(self.float64_vectors),
                        self._wp_n_real, self.capacity], device=str(self.device))
        self.status[STATUS_EDGE_OVERFLOW:STATUS_EDGE_OVERFLOW+1] |= (
            (self.num_neighbors != self._counts).any().to(torch.int64).reshape(1))
''' + source[end:]
    # Upstream split these stages out of search; direct CSR replaces all three.
    for name in ('_destination_rows', '_fill', '_source_rows'):
        if 'self.' + name + '(' in source:
            raise ValueError('unexpected reader of retired graph stage: ' + name)
        replace_method(name, '')
    return source


@contextmanager
def direct_csr(directory):
    global ACTIVE
    from erstream.backends.dpa4c.runtime_ops import sto_minimal_graph
    from nvalchemiops.neighbors.cell_list import kernels
    if ACTIVE is not None: raise RuntimeError('nested direct CSR lowering unsupported')
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    original = Path(kernels.__file__); text = generate_kernel(original.read_text()); path = directory / 'direct_csr_kernels.py'
    if path.exists():
        if path.read_text() != text: raise ValueError('preserve different generated CSR source')
    else: path.write_text(text)
    digest = hashlib.sha256(path.read_bytes()).hexdigest(); name = 'erstream.backends.dpa4c.runtime_ops._generated_direct_csr_' + digest
    spec = importlib.util.spec_from_file_location(name, path); module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module; spec.loader.exec_module(module)
    previous = sto_minimal_graph.narrow_edge_indices
    record = dict(count_calls=0, fill_calls=0, generated=[], dense_query_bytes=0,
                  upstream_sha256=hashlib.sha256(original.read_bytes()).hexdigest(), generated_kernel_sha256=digest,
                  generated_kernel_path=str(path), contract='Two full symmetric traversals; unchanged cutoff/images; explicit two-row CSR output ABI; FP64 geometry to FP32 vectors')
    def lower(source):
        lowered = lower_producer(previous(source)); record['generated'].append(hashlib.sha256(lowered.encode()).hexdigest()); return lowered
    ACTIVE = dict(module=module, record=record); sto_minimal_graph.narrow_edge_indices = lower
    try: yield record
    finally: sto_minimal_graph.narrow_edge_indices = previous; ACTIVE = None
