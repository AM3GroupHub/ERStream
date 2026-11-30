# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Qualified inference sessions with persistent lowering and explicit fallback.

A runtime adapter must supply actual workload identities and backend eligibility
checks. Sessions hold exclusive ownership of process-scoped kernel dispatch.
They reuse a lowering across calls, avoiding table/weight repacking each MD step.
This API selects measured plans; it does not infer unknown costs or admit OOMs.
"""
from contextlib import AbstractContextManager, ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from erstream.backends.session import DispatchLock
from typing import Callable

from .lr_inference_plan import InferencePlanCache, WorkloadKey


class UnsupportedPlan(Exception):
    """A backend rejected a configuration before numerical evaluation began."""


@dataclass(frozen=True)
class InferenceBackend:
    eligible: Callable[[WorkloadKey, dict], str | None]
    # Exit restores dispatch AND derived reference state before fallback.
    activate: Callable[[dict], AbstractContextManager]


_DISPATCH_LOCK = DispatchLock()


class QualifiedInferenceOptimizer:
    def __init__(self, cache: InferencePlanCache, backends: dict[str, InferenceBackend], *,
                 source_root: Path, evidence_root: Path):
        self.cache = cache
        self.backends = dict(backends)
        self.source_root = source_root.resolve()
        self.evidence_root = evidence_root.resolve()

    @contextmanager
    def session(self, reference, workload_provider, *, objective='balanced', allocated_budget_bytes=None):
        """Use the reference callable under an eligible, verified lowering.

        Provider reads model/physics/graph/runtime identities from real inputs.
        Unknown/BEC-off keys use reference execution if no qualified plan exists.
        Backend guards must reject unsupported models before changing dispatch.
        Backend exit must restore/rebuild derived graph state as well as hooks
        before the same reference callable can safely run without the lowering.
        Numerical exceptions propagate; they never trigger silent reevaluation.
        Caller results retain their ordinary ownership contract.
        """
        if objective not in ('speed', 'capacity', 'balanced'):
            raise ValueError('invalid objective')
        if not _DISPATCH_LOCK.acquire(blocking=False):
            raise RuntimeError('inference dispatch is owned by another session')
        session = InferenceSession(self, reference, workload_provider, objective, allocated_budget_bytes)
        try:
            yield session
        finally:
            try:
                session.close()
            finally:
                _DISPATCH_LOCK.release()


class InferenceSession:
    def __init__(self, optimizer, reference, provider, objective, budget):
        self.optimizer, self.reference, self.provider = optimizer, reference, provider
        self.objective, self.budget = objective, budget
        self._active = ExitStack()
        self._digest = None
        self._stamps = {}
        self._identities = {}
        self._cache_version = None
        self._closed = False
        self.decision = dict(path='reference', reason='not evaluated')
        self.records = dict(calls=0, optimized_calls=0, reference_calls=0, replans=0, failures=0)

    def _file_stamps(self, decision):
        stamps = {}
        for root, entries in ((self.optimizer.source_root, decision.get('source_sha256', {})),
                              (self.optimizer.evidence_root, decision.get('evidence_sha256', {}))):
            for name in entries:
                path = (root/name).resolve()
                if not path.is_relative_to(root):
                    continue
                try:
                    stat = path.stat()
                    stamps[path] = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                except FileNotFoundError:
                    stamps[path] = None
        return stamps

    def _unchanged(self):
        try:
            return self._stamps == self._file_stamps(self._identities)
        except (OSError, UnsupportedPlan):
            return False

    def _select(self, key):
        self._active.close()
        self._active = ExitStack()
        self.records['replans'] += 1
        decision = self.optimizer.cache.select(key, objective=self.objective,
            allocated_budget_bytes=self.budget, source_root=self.optimizer.source_root,
            evidence_root=self.optimizer.evidence_root)
        if decision['path'] == 'optimized':
            implementation = decision['implementation']
            identity = implementation.get('native_library_sha256')
            backend = self.optimizer.backends.get(identity)
            reason = 'backend is not registered' if backend is None else backend.eligible(key, deepcopy(implementation))
            if reason:
                decision = dict(path='reference', reason=reason)
            else:
                try:
                    self._active.enter_context(backend.activate(deepcopy(implementation)))
                except UnsupportedPlan as exc:
                    self._active.close()
                    self._active = ExitStack()
                    decision = dict(path='reference', reason=str(exc))
        self.decision = decision
        self._identities = self.optimizer.cache.identity_paths(key)
        self._stamps = self._file_stamps(self._identities)
        self._cache_version = (id(self.optimizer.cache), self.optimizer.cache.revision)
        self._digest = key.digest()

    def __call__(self, *args, **kwargs):
        if self._closed:
            raise RuntimeError('inference session is closed')
        key = self.provider(*args, **kwargs)
        if not isinstance(key, WorkloadKey):
            raise TypeError('workload provider must return a WorkloadKey')
        if (key.digest() != self._digest or not self._unchanged()
                or self._cache_version != (id(self.optimizer.cache), self.optimizer.cache.revision)):
            self._select(key)
        if self.decision['path'] == 'optimized':
            backend = self.optimizer.backends.get(self.decision['implementation'].get('native_library_sha256'))
            reason = ('backend is not registered' if backend is None else
                      backend.eligible(key, deepcopy(self.decision['implementation'])))
            if reason:
                self._active.close()
                self._active = ExitStack()
                self.decision = dict(path='reference', reason=reason)
        self.records['calls'] += 1
        self.records[self.decision['path'] + '_calls'] += 1
        try:
            return self.reference(*args, **kwargs)
        except BaseException:
            self.records['failures'] += 1
            raise

    def close(self):
        if not self._closed:
            self._closed = True
            self._active.close()
