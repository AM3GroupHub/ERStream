# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Cross-family ownership of process-scoped inference hooks.

MACE calls retain their existing internal serialization. A DPA session owns its
hooks for its lifetime, so neither family may enter while the other owns hooks.
"""
from contextlib import contextmanager
from threading import Lock, get_ident

_LOCK = Lock()
_OWNERS = {'mace': 0, 'dpa4c': 0}
_DPA_THREAD = None
_DISPATCH_COUNT = 0


@contextmanager
def hook_ownership(family):
    global _DPA_THREAD
    if family not in _OWNERS:
        raise ValueError('unknown hook owner')
    with _LOCK:
        if _OWNERS['dpa4c'] or _DISPATCH_COUNT or (family == 'dpa4c' and _OWNERS['mace']):
            raise RuntimeError('process-scoped inference hooks are owned by another session/family')
        _OWNERS[family] += 1
        if family == 'dpa4c':_DPA_THREAD = get_ident()
    try:
        yield
    finally:
        with _LOCK:
            _OWNERS[family] -= 1
            if family == 'dpa4c':_DPA_THREAD = None


class DispatchLock:
    """Nonblocking DPA dispatch lock with atomic cross-family ownership checks.

    The existing candidate, resolved and preflight sessions keep one shared lock.
    Private sessions also block MACE entry; public DPA setup can use the lock
    only from its owning thread. No model plugin import belongs to this module.
    """
    def __init__(self):
        self._lock = Lock()

    def acquire(self, blocking=False):
        global _DISPATCH_COUNT
        if blocking:
            raise ValueError('inference dispatch acquisition must be nonblocking')
        with _LOCK:
            if _OWNERS['mace'] or (_OWNERS['dpa4c'] and _DPA_THREAD != get_ident()):
                return False
            if not self._lock.acquire(blocking=False):
                return False
            _DISPATCH_COUNT += 1
            return True

    def release(self):
        global _DISPATCH_COUNT
        with _LOCK:
            self._lock.release()
            _DISPATCH_COUNT -= 1

    def locked(self):
        return self._lock.locked()
