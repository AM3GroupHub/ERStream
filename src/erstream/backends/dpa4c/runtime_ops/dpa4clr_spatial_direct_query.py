# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Experimental cell-order scheduling of the existing symmetric direct query.

Retain the upstream half-cell traversal and symmetric two-row atomic writes.
Change only the thread-to-central-atom map, reading the existing cell_atom_list.
No atom relabeling, gathered position scratch, output remapping or new physics.
Generated upstream source preserves its Apache-2.0 license and source receipt.
"""
from contextlib import contextmanager
import hashlib
import importlib.util
from pathlib import Path
import sys

ACTIVE = None


def lower_kernel(source):
    old = '''        elif ATOM_CENTRIC_DIRECT:
            if row >= positions.shape[0]:
                return
            atom_idx = row
            output_row = atom_idx'''
    new = '''        elif ATOM_CENTRIC_DIRECT:
            if row >= positions.shape[0]:
                return
            atom_idx = cell_atom_list[row]
            output_row = atom_idx'''
    if source.count(old)!=1:
        raise ValueError('unsupported upstream atom-centric query contract')
    source=source.replace(old,new)
    # The direct scheduling family has a distinct profiled kernel name.
    marker='        else "_cell_list_build_neighbor_matrix"'
    if source.count(marker)!=1:raise ValueError('unsupported upstream kernel naming contract')
    return source.replace(marker,'        else "_cell_list_build_neighbor_matrix_cell_order"')


def query_cell_list(*args, **kwargs):
    from nvalchemiops.torch.neighbors.cell_list import query_cell_list as upstream
    from nvalchemiops.neighbors.cell_list import launchers
    if ACTIVE is None:raise RuntimeError('cell-order query requires its scoped lowering')
    if kwargs.get('target_indices') is not None:
        ACTIVE['record']['partial_fallback_calls']+=1
        return upstream(*args, **kwargs)
    previous=launchers.get_query_cell_list_kernel

    def select(dtype, **options):
        if options.get('strategy','atom_centric')!='atom_centric' or options.get('atom_centric_path')!='direct' or any(options.get(k,False) for k in ('batched','selective','partial','half_fill','return_vectors','return_distances','coarsened')) or options.get('pair_fn') is not None:
            raise ValueError('cell-order direct query supports only the full single-system symmetric direct contract')
        ACTIVE['record']['kernel_selections']+=1
        return ACTIVE['module'].get_query_cell_list_kernel(dtype, **options)

    launchers.get_query_cell_list_kernel=select
    try:
        ACTIVE['record']['query_calls']+=1
        return upstream(*args, **kwargs)
    finally:
        launchers.get_query_cell_list_kernel=previous


@contextmanager
def spatial_direct_query(directory):
    global ACTIVE
    from erstream.backends.dpa4c.runtime_ops import sto_destination_graph
    from nvalchemiops.neighbors.cell_list import kernels
    if ACTIVE is not None:raise RuntimeError('nested spatial direct lowering unsupported')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    original=Path(kernels.__file__).resolve();source=lower_kernel(original.read_text())
    path=directory/'cell_order_query_kernels.py'
    if path.exists():
        if path.read_text()!=source:raise ValueError('preserve different generated kernel source')
    else:path.write_text(source)
    generated_sha=hashlib.sha256(path.read_bytes()).hexdigest()
    name='erstream.backends.dpa4c.runtime_ops._generated_cell_order_query_'+generated_sha
    module=sys.modules.get(name)
    if module is None:
        spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
        sys.modules[name]=module
        try:spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(name,None)
            raise
    elif hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()!=generated_sha:
        raise ValueError('cached query module source identity changed')
    previous=sto_destination_graph.generate
    record=dict(status='experimental',generated=[],query_calls=0,kernel_selections=0,partial_fallback_calls=0,
                upstream_kernel_path=str(original),upstream_kernel_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
                generated_kernel_path=str(path),generated_kernel_sha256=generated_sha,
                loaded_kernel_path=str(Path(module.__file__).resolve()),
                scratch_bytes_per_atom=0,
                contract='Read existing cell_atom_list thread map; retain direct symmetric traversal/atomics and original atom IDs; partial targets use unchanged upstream query',
                scope='Unadmitted single-stream inference experiment; reference queries are outside the launcher override')
    def generate(original_path, **kwargs):
        text=previous(original_path, **kwargs)
        marker='            query_cell_list(\n'
        if text.count(marker)!=1:raise ValueError('unsupported neighbor producer query contract')
        text=text.replace(marker,'            from erstream.backends.dpa4c.runtime_ops.dpa4clr_spatial_direct_query import query_cell_list\n'+marker)
        record['generated'].append(dict(original_sha256=hashlib.sha256(original_path.read_bytes()).hexdigest(),
                                       lowered_sha256=hashlib.sha256(text.encode()).hexdigest()))
        return text
    ACTIVE=dict(module=module,record=record);sto_destination_graph.generate=generate
    try:yield record
    finally:
        sto_destination_graph.generate=previous;ACTIVE=None
