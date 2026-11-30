# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Graph admission and side-stream ownership; no CUDA discovery on import.

Cache keys/accounting retain existing ERStream control. Admission refusal follows a
bounded capture pool; capture arithmetic is unchanged.
"""
from collections import OrderedDict
from contextlib import contextmanager
import os
import threading
from types import MappingProxyType

import torch

from erstream.core.pair.graph_keys import canonical_key


class CaptureCache:
    """Capture each key once; production admission never evicts a resident."""
    def __init__(self):
        self.max_entries = int(os.environ.get('ERS_CUDA_GRAPH_MAX_ENTRIES', '8'))
        self.max_pool_bytes = int(os.environ.get('ERS_CUDA_GRAPH_MAX_POOL_BYTES', str(4 * 1024**3)))
        if self.max_entries < 1 or self.max_pool_bytes < 1:
            raise ValueError('ERS_CUDA_GRAPH_MAX_ENTRIES/MAX_POOL_BYTES must be positive')
        self.diagnostic_eviction = os.environ.get('ERS_CUDA_GRAPH_DIAGNOSTIC_EVICTION', '0') == '1'
        self.per_entry_stream = os.environ.get('ERS_CUDA_GRAPH_DIAGNOSTIC_PER_ENTRY_STREAM', '0') == '1'
        self._side_streams = {}
        self._rejected = []
        self._failed_admission = False
        self._closed = False
        self._entries = OrderedDict()
        self._lock = threading.Lock()
        self._closing_thread = None
        self.stats = dict(captures=0, replays=0, evictions=0, pool_bytes=0, peak_pool_bytes=0,
                          max_entries=self.max_entries, max_pool_bytes=self.max_pool_bytes)

    @property
    def entries(self):
        # GraphSchedule and diagnostics can inspect but cannot mutate the LRU.
        return MappingProxyType(self._entries)

    @contextmanager
    def _exclusive(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('ERS_CUDA_GRAPHS: concurrent/reentrant cache use')
        try:
            yield
        finally:
            self._lock.release()

    def close(self):
        # Entry teardown/finalizers may reenter close on this same thread.
        if self._closing_thread == threading.get_ident():
            return
        with self._exclusive():
            self._closing_thread = threading.get_ident()
            self._closed = True
            first_error = None
            try:
                while self._entries:
                    try:
                        self._evict()
                    except BaseException as exc:
                        if first_error is None:
                            first_error = exc
                while self._rejected:
                    try:
                        self._rejected.pop().close()
                    except BaseException as exc:
                        if first_error is None:
                            first_error = exc
                if first_error is not None:
                    raise first_error
            finally:
                self._closing_thread = None

    def evict(self):
        if not self.diagnostic_eviction:
            raise RuntimeError('ERS_CUDA_GRAPHS: production no-eviction policy; close the cache explicitly')
        with self._exclusive():
            self._evict()

    def _evict(self):
        # Detach atomically, before callbacks, without re-hashing a stored key.
        _, entry = self._entries.popitem(last=False)
        self.stats['pool_bytes'] -= entry.pool_bytes
        self.stats['evictions'] += 1
        entry.close()

    def run(self, key, forward, reverse, inputs, backward):
        with self._exclusive():
            return self._run(canonical_key(key), forward, reverse, inputs, backward)

    def create_entry(self, forward, reverse, inputs):
        raise NotImplementedError

    def side_stream(self, inputs):
        if not inputs or not isinstance(inputs[0], torch.Tensor) or inputs[0].device.type != 'cuda':
            return None  # CPU control-test adapters never discover CUDA.
        device = inputs[0].device
        if self.per_entry_stream:
            return torch.cuda.Stream(device=device)
        if device not in self._side_streams:
            self._side_streams[device] = torch.cuda.Stream(device=device)
        return self._side_streams[device]

    def _run(self, key, forward, reverse, inputs, backward):
        """Adapted CapturePool._prepare's bucket/byte refusal and no-retry policy
        to existing lazy ERStream keys. Quarantine retains rejected storage;
        diagnostic-only eviction preserves the historical bisect control.
        """
        if self._closed:
            raise RuntimeError('ERS_CUDA_GRAPHS: cache is closed; construct a new cache')
        if self._failed_admission:
            raise RuntimeError('ERS_CUDA_GRAPHS: cache poisoned by pool-byte admission failure; close cache')
        if key not in self._entries:
            if self.diagnostic_eviction:
                reserve = max((e.pool_bytes for e in self._entries.values()), default=0)
                while self._entries and (len(self._entries) >= self.max_entries or
                        self.stats['pool_bytes'] + reserve > self.max_pool_bytes):
                    self._evict()
            elif len(self._entries) >= self.max_entries:
                raise RuntimeError('ERS_CUDA_GRAPHS: no-eviction entry budget exceeded; '
                                   'increase ERS_CUDA_GRAPH_MAX_ENTRIES')
            entry = self.create_entry(forward, reverse, inputs)
            self.stats['captures'] += 2
            if self.diagnostic_eviction:
                while self._entries and self.stats['pool_bytes'] + entry.pool_bytes > self.max_pool_bytes:
                    self._evict()
            if self.stats['pool_bytes'] + entry.pool_bytes > self.max_pool_bytes:
                # Size is only known after capture. Quarantine until explicit
                # close, poison admission, and never reset/retry this shape.
                self._rejected.append(entry)
                self._failed_admission = True
                raise RuntimeError(f'ERS_CUDA_GRAPHS: no-eviction pool-byte budget exceeded; '
                                   f'family requires {entry.pool_bytes}, resident {self.stats["pool_bytes"]}, '
                                   f'budget is {self.max_pool_bytes}; increase ERS_CUDA_GRAPH_MAX_POOL_BYTES')
            self._entries[key] = entry
            self.stats['pool_bytes'] += entry.pool_bytes
            self.stats['peak_pool_bytes'] = max(self.stats['peak_pool_bytes'], self.stats['pool_bytes'])
        self._entries.move_to_end(key)
        result = self._entries[key].run(inputs, backward)
        self.stats['replays'] += 1
        return result

