# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Invocation-boundary retirement of evaluator-owned observable references.

This opt-in adapter requires exclusive evaluation. Existing result maps held by
callers remain intact; the evaluator's results cache is invalid until a new call
succeeds. Forces used by an integrator are never rebound or modified here.
"""
from contextlib import contextmanager
import hashlib
import inspect


def retire_observable_cache(evaluator):
    """Drop this owner's map, never clear or mutate a caller-retained map."""
    if not isinstance(evaluator.results, dict):
        raise TypeError('observable cache must be a dictionary')
    cache_type = type(evaluator.results)
    entries = len(evaluator.results)
    evaluator.results = cache_type()
    return entries


@contextmanager
def observable_cache_retirement(evaluator_type):
    """Retire after public input validation, before the expensive evaluation.

    The audited implementation publishes a new result map after evaluation;
    its numerical worker must not read the previous results. GPU storage may
    be reclaimed only when no external owner remains. No empty_cache or device
    synchronization is introduced. A failed evaluation leaves an empty cache.
    """
    original = evaluator_type._evaluate
    source = inspect.getsource(original)
    if 'self.results' in source:
        raise ValueError('numerical evaluation depends on cached results')
    record = dict(calls=0, retired_entries=0, errors=0,
        evaluated_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        contract='exclusive evaluation; caller maps/tensors preserved; cache invalid on failure')

    def evaluate(self, *args, **kwargs):
        record['retired_entries'] += retire_observable_cache(self)
        record['calls'] += 1
        try:
            return original(self, *args, **kwargs)
        except BaseException:
            record['errors'] += 1
            raise

    evaluator_type._evaluate = evaluate
    try:
        yield record
    finally:
        evaluator_type._evaluate = original
