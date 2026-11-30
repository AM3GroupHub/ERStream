# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Borrow whole-system node coordinates for guarded no-coordinate-VJP inference."""
from contextlib import contextmanager
import hashlib
import inspect
from pathlib import Path
import textwrap

import torch


@contextmanager
def readonly_graph_coordinates(output):
    from deepmd_lr.nvalchemi import driver
    from erstream.backends.dpa4c.runtime_ops import sto_inference_executor as executor

    original = driver.partition_graph
    signature = inspect.signature(original)
    source = textwrap.dedent(inspect.getsource(original))
    old = 'node_coord = nodes.unsqueeze(0).clone().requires_grad_(requires_grad)'
    new = 'node_coord = nodes.unsqueeze(0)  # readonly caller-owned inference coordinates'
    if source.count(old) != 1:
        raise ValueError('partition_graph coordinate ownership contract changed')
    lowered = source.replace(old, new)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'readonly_partition_graph.py'
    path.write_text(lowered)
    namespace = dict(original.__globals__)
    exec(compile(lowered, str(path), 'exec'), namespace)
    compiled = namespace[original.__name__]
    record = dict(calls=0, fallback_calls=0, avoided_clone_bytes=0, producer_classes={},
        source=str(path), source_sha256=hashlib.sha256(lowered.encode()).hexdigest(),
        original_sha256=hashlib.sha256(source.encode()).hexdigest(),
        contract='Active single-stream whole-system CUDA FP64 CSR inference; no coordinate '
                 'VJP or strain; coordinates borrowed read-only through graph retirement. '
                 'Returned coordinate view aliases caller storage and is never published as an observable.')

    def evaluate(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        values = bound.arguments
        coord = values['coord']
        supported = (executor.ACTIVE.get() is not None and values['part'].is_whole_system
            and values['with_csr'] and not values['requires_grad'] and values['strain'] is None
            and isinstance(coord, torch.Tensor) and coord.device.type == 'cuda'
            and coord.dtype == values['dtype'] == torch.float64
            and coord.device == torch.device(values['device'])
            and coord.ndim == 2 and coord.shape[1] == 3 and coord.is_contiguous()
            and not coord.requires_grad)
        if not supported:
            record['fallback_calls'] += 1
            return original(*args, **kwargs)
        # The canonical graph adapter is installed inside this outer scope.
        # Preserve its current producer rather than the class captured at setup.
        compiled.__globals__['GpuNeighborList'] = driver.GpuNeighborList
        version = coord._version
        result = compiled(*args, **kwargs)
        node_coord = result[2]
        # Host metadata only: enforce the intended alias and gradient boundary.
        if node_coord.data_ptr() != coord.data_ptr() or node_coord.requires_grad or coord._version != version:
            raise RuntimeError('readonly graph coordinate alias contract violated')
        producer = values['part'].neighbor_list_on(values['device']).__class__
        key = producer.__module__ + '.' + producer.__name__
        record['producer_classes'][key] = record['producer_classes'].get(key, 0) + 1
        record['calls'] += 1
        record['avoided_clone_bytes'] += coord.numel() * coord.element_size()
        return result

    driver.partition_graph = evaluate
    try:
        yield record
    finally:
        driver.partition_graph = original
