# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Opt-in, inclusive host-wall phase timers. No hooks are installed when disabled.

CUDA fences deliberately perturb overlap; these are diagnostic times, not a
production throughput measurement. Nested phases overlap and must not be summed.
"""
import os
import time
from functools import wraps

import torch


class RankProfiler:
    def __init__(self, device):
        self.device = torch.device(device)
        self.phases = {}
        self._depth = 0

    def sync(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def reset(self):
        self.sync()
        self.phases.clear()

    def wrap(self, name, fn):
        @wraps(fn)
        def measured(*args, **kwargs):
            self.sync()
            start = time.perf_counter()
            events = None
            if self.device.type == 'cuda':
                with torch.cuda.device(self.device):
                    events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                    events[0].record()
            outer = self._depth == 0
            self._depth += 1
            try:
                return fn(*args, **kwargs)
            finally:
                self._depth -= 1
                if events is not None:
                    with torch.cuda.device(self.device):
                        events[1].record()
                self.sync()
                if events is not None:
                    seconds = events[0].elapsed_time(events[1]) / 1000
                    self.phases['gpu_' + name] = self.phases.get('gpu_' + name, 0.) + seconds
                    if outer:
                        self.phases['gpu_outer'] = self.phases.get('gpu_outer', 0.) + seconds
                self.phases[name] = self.phases.get(name, 0.0) + time.perf_counter() - start
        return measured

    def bind(self, obj, names):
        for method, phase in names.items():
            setattr(obj, method, self.wrap(phase, getattr(obj, method)))


def enable(device):
    if os.environ.get('ERS_PROFILE') != '1':
        return None
    return RankProfiler(device)


def begin(ev):
    """Reset all ranks before dispatch; called only on an enabled evaluator."""
    ev._rank_profile.reset()
    for w in range(1, getattr(ev, 'W', 1)):
        ev.inqs[w].put(('profile_reset',))


def collect(ev, times):
    p = ev._rank_profile
    p.sync()
    ranks = {0: dict(p.phases, **{f'stage_{k}': v for k, v in times.items()})}
    for w in range(1, getattr(ev, 'W', 1)):
        ev.inqs[w].put(('profile',))
    for _ in range(1, getattr(ev, 'W', 1)):
        _, rank, phases = ev._get('profile')
        ranks[rank] = phases
    return ranks
