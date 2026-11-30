# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Bound optional runtime coordinate-descent tuning without changing Torch files.

The established launcher remains runnable when optional benchmarking cannot fit.
This does not bound mandatory multi-config tuning or certify total inference fit.
"""
from contextlib import contextmanager
import hashlib
import inspect
from pathlib import Path


def dependency_sources():
    from torch._inductor.runtime import benchmarking, triton_heuristics
    return {name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            for name, module in (('inductor_benchmarking', benchmarking),
                                 ('inductor_triton_heuristics', triton_heuristics))}


def choose_tuning(free_bytes, scratch_bytes, reserve_bytes):
    if min(free_bytes, scratch_bytes, reserve_bytes) < 0:
        raise ValueError('negative tuning memory budget')
    return free_bytes >= scratch_bytes + reserve_bytes


@contextmanager
def bounded_coordinate_tuning(reserve_bytes=128 * 1024**2):
    import torch
    from torch._inductor.runtime import benchmarking, triton_heuristics
    from torch._inductor.runtime.hints import HeuristicType
    if not isinstance(reserve_bytes, int) or reserve_bytes < 0:
        raise ValueError('reserve_bytes must be a nonnegative integer')
    cls = triton_heuristics.CachingAutotuner
    previous = cls.coordinate_descent_tuning
    source = inspect.getsource(benchmarking.InductorBenchmarker.benchmark_gpu)
    if 'torch.empty(self.L2_cache_size // 4, dtype=torch.int, device="cuda")' not in source:
        raise RuntimeError('Inductor benchmark scratch allocation contract changed')
    if tuple(inspect.signature(previous).parameters) != ('self', 'launcher', 'args', 'kwargs'):
        raise RuntimeError('coordinate tuning interface changed')
    record = dict(policy='optional-coordinate-tuning-device-free-budget-v1', reserve_bytes=reserve_bytes,
                  dependency_sha256=dependency_sources(), allowed_calls=0, skipped_calls=0, decisions=[], omitted_decisions=0,
                  scope='Optional coordinate-descent scratch only; mandatory autotuning and operator workspaces remain separate')
    skipped = set()
    def coordinate(self, launcher, *args, **kwargs):
        # These are never coordinate-tuned by Inductor; avoid needless device queries.
        if getattr(self,'heuristic_type',None) in (HeuristicType.TEMPLATE,HeuristicType.USER_AUTOTUNE,HeuristicType.FIXED):
            return previous(self,launcher,*args,**kwargs)
        # Scoped references retain identity until restore, preventing id reuse.
        if self in skipped:
            record['skipped_calls'] += 1
            return launcher
        with torch.cuda.device(self.device_props.index):
            free, _ = torch.cuda.mem_get_info()
            scratch = int(torch.cuda.get_device_properties(self.device_props.index).L2_cache_size)
        allowed = choose_tuning(free, scratch, reserve_bytes)
        if len(record['decisions']) < 64:
            record['decisions'].append(dict(kernel=self.inductor_meta.get('kernel_name'), free_bytes=free,
                                           scratch_bytes=scratch, allowed=allowed))
        else:record['omitted_decisions'] += 1
        if not allowed:
            skipped.add(self); record['skipped_calls'] += 1
            return launcher
        record['allowed_calls'] += 1
        return previous(self, launcher, *args, **kwargs)
    cls.coordinate_descent_tuning = coordinate
    try:
        yield record
    finally:
        cls.coordinate_descent_tuning = previous
