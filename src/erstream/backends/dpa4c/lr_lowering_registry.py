# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Route qualified execution recipes to their matching native lowering.

Selection uses library identity and schedule, not material names. The measured
plan cache remains responsible for costs and admission. This registry only
prevents a selected recipe from reaching an incompatible execution backend.
"""
from contextlib import contextmanager

from .lr_inference_executor import InferenceBackend, UnsupportedPlan


class CudaLoweringRegistry:
    def __init__(self):
        self._lowerings = {}

    def register(self, lowering, *, schedule='retained-heads-v1'):
        if not isinstance(schedule, str) or not schedule:
            raise ValueError('execution schedule must be a nonempty string')
        key = (lowering.identity, schedule)
        if key in self._lowerings:
            raise ValueError('native library/schedule already registered')
        self._lowerings[key] = lowering

    def _resolve(self, recipe):
        key = (recipe.get('native_library_sha256'), recipe.get('execution_schedule', 'retained-heads-v1'))
        try:
            return self._lowerings.get(key)
        except TypeError:
            return None

    def eligible(self, workload, recipe):
        lowering = self._resolve(recipe)
        if lowering is None:
            return 'unregistered native library/execution schedule'
        return lowering.eligible(workload, recipe)

    @contextmanager
    def activate(self, recipe):
        lowering = self._resolve(recipe)
        if lowering is None:
            raise UnsupportedPlan('unregistered native library/execution schedule')
        with lowering.activate(recipe) as record:
            yield record

    def backend(self):
        return InferenceBackend(self.eligible, self.activate)
