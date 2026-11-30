# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
#!/usr/bin/env python3
"""Process-local destination-only neighbor graph for fully streamed force/BEC.

The physical neighbor search, overflow handling, periodic shifts and edge order
are unchanged. Remove source CSR allocation/construction when no consumer needs
it; retain guard-edge clearing as a separate two-thread kernel.
"""

import hashlib
from dataclasses import asdict
from ..config import resolve_config
from ..compat.toolkit_ops import registry, require_installed
import importlib.util
import sys
from contextlib import contextmanager
from pathlib import Path


def generate(original, *, config=None):
    config = resolve_config(config)
    source = original.read_text()
    if hashlib.sha256(source.encode()).hexdigest() != registry()['backend_neighbor_sha256']:
        raise ValueError('unknown frozen backend neighbor producer')
    marker = 'from __future__ import annotations\n'
    if source.count(marker) != 1:
        raise ValueError('neighbor module preamble changed')
    source = source.replace(marker, marker +
        'from erstream.backends.dpa4c.config import DPA4CConfig\n' +
        'config = DPA4CConfig(**' + repr(asdict(config)) + ')\ncell_grid_receipts = []\n')
    # Always bind the cap explicitly: the dependency's own default coarsens the
    # grid 8x once the natural grid exceeds 524288 cells.
    from ..cell_grid import DEFAULT_MAX_NBINS
    call = 'estimate_cell_list_sizes(box, self._pbc, self.rcut, max_nbins=' + repr(DEFAULT_MAX_NBINS) + ')'
    if config.cell_list_max_nbins is not None:
        call = 'estimate_cell_list_sizes(box, self._pbc, self.rcut, max_nbins=config.cell_list_max_nbins)'
    old = '        n_cells, radius = estimate_cell_list_sizes(box, self._pbc, self.rcut)'
    if source.count(old) != 1:
        raise ValueError('neighbor size-estimate producer changed')
    source = source.replace(old,
        '        from erstream.backends.dpa4c.cell_grid import plan_grid, record_grid\n'
        '        _grid_plan = plan_grid(box, self.rcut, config=config, pbc=self._pbc, nodes=self.n_node)\n'
        '        n_cells, radius = ' + call + '\n'
        '        self._cell_grid_receipt = record_grid(self, box, config=config, actual_cells=n_cells, radius=radius, expected=_grid_plan)\n'
        '        cell_grid_receipts[:] = [self._cell_grid_receipt]')
    source = source.replace(
        "self.source_order = torch.zeros(cap, dtype=torch.int64, device=dev)",
        "self.source_order = None",
    )
    source = source.replace(
        "self.source_row_ptr = torch.zeros(n + 1, dtype=torch.int64, device=dev)",
        "self.source_row_ptr = None",
    )
    source = source.replace(
        "self._src_count = torch.zeros(n, dtype=torch.int32, device=dev)",
        "self._src_count = torch.zeros(1, dtype=torch.int32, device=dev)",
    )
    source = source.replace(
        "self._cursor = torch.zeros(n, dtype=torch.int32, device=dev)",
        "self._cursor = torch.zeros(1, dtype=torch.int32, device=dev)",
    )
    source = source.replace(
        "    wp.atomic_add(src_count, j, 1)",
        "    # Source CSR is not consumed by the streaming evaluator.",
    )
    old = """        self._wp_sorder = wp.from_torch(
            self.source_order, dtype=wp.int64, requires_grad=False
        )"""
    assert source.count(old) == 1
    source = source.replace(old, "        self._wp_sorder = None")
    start = source.index("            torch.cumsum(\n                self._src_count,")
    end = source.index('        mark("source")', start)
    source = (
        source[:start]
        + """            wp.launch(
                _clear_guards, dim=2,
                inputs=[self._wp_src, self._wp_dst, self._wp_eshift,
                        self._wp_evec, self._wp_evec64, int(self.float64_vectors),
                        self._wp_n_real, self.capacity],
                device=str(self.device),
            )
"""
        + source[end:]
    )
    marker = "def _round_up("
    start = source.index(marker)
    source = (
        source[:start]
        + """@wp.kernel(enable_backward=False)
def _clear_guards(
    src: wp.array(dtype=wp.int64), dst: wp.array(dtype=wp.int64),
    shifts: wp.array(dtype=wp.vec3i), vectors: wp.array(dtype=wp.vec3f),
    vectors64: wp.array(dtype=wp.vec3d), want64: wp.int32,
    n_real: wp.array(dtype=wp.int64), cap: wp.int32,
):
    e = n_real[0] + wp.int64(wp.tid())
    if e < wp.int64(cap):
        src[e] = wp.int64(0)
        dst[e] = wp.int64(0)
        shifts[e] = wp.vec3i(0, 0, 0)
        vectors[e] = wp.vec3f(0.0, 0.0, 0.0)
        if want64 != 0:
            vectors64[e] = wp.vec3d(0.0, 0.0, 0.0)


"""
        + source[start:]
    )
    source = source.replace(
        "        if compact:\n            n = int(self.n_real) + 2",
        "        if compact:\n            raise ValueError("
        '"Destination-only graph requires streamed whole-system inference")'
        "\n            n = int(self.n_real) + 2",
    )
    return source


@contextmanager
def destination_graph(directory, *, config=None):
    config = resolve_config(config)
    profile = require_installed(config.toolkit_ops)
    from deepmd_lr.nvalchemi import driver, nlist

    directory.mkdir(parents=True, exist_ok=True)
    original = Path(nlist.__file__)
    path = directory / "destination_nlist.py"
    text = generate(original, config=config)
    if path.exists():
        assert path.read_text() == text, "Do not overwrite a different generated graph"
    else:
        path.write_text(text)
    name = "erstream.backends.dpa4c.runtime_ops._generated_destination_nlist"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    previous_class, previous_check = driver.GpuNeighborList, driver._csr_views
    driver.GpuNeighborList = module.GpuNeighborList
    driver._csr_views = lambda graph: graph.destination_row_ptr is not None
    info = dict(
        original_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
        generated_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        generated_path=str(path),
        toolkit_profile=profile, cell_grids=module.cell_grid_receipts, requested_max_nbins=config.cell_list_max_nbins,
        cell_bin_profile=config.cell_bin_profile,
    )
    try:
        yield info
    finally:
        driver.GpuNeighborList, driver._csr_views = previous_class, previous_check
