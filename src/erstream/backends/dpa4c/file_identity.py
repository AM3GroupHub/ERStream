# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Stat-validated file contents for per-call source/ABI identity guards.

Lowering guards re-check the identity of their Python, native and dependency
sources on every MD call. Re-reading and re-hashing them costs tens of file
opens per step, which a shared or network filesystem turns into a large
per-step floor. This cache returns the same bytes, text or SHA-256 while the
file's stat identity (device, inode, size, mtime_ns, ctime_ns) is unchanged,
and re-reads it otherwise, so a modified or replaced file is still detected.

Racy entries follow the usual rule: a file whose mtime or ctime is not older
than ``RACY_SECONDS`` when it is read is not cached, because a same-size write
within the timestamp granularity would keep its stamp unchanged.
"""
import hashlib
import os
import threading
import time

RACY_SECONDS = 2.0
# Larger files keep only their digest; their bytes are re-read on request.
MAX_CACHED_BYTES = 8 << 20
_CACHE = {}
_LOCK = threading.Lock()


def stamp(path):
    """The stat identity of ``path`` (follows symlinks, like the readers)."""
    s = os.stat(path)
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def _entry(path):
    key = os.fspath(path)
    before = stamp(key)
    with _LOCK:
        cached = _CACHE.get(key)
    if cached is not None and cached[0] == before and cached[1] is not None:
        return cached
    with open(key, 'rb') as handle:
        data = handle.read()
    after = stamp(key)
    entry = (after, data, hashlib.sha256(data).hexdigest())
    racy = time.time_ns() - max(after[3], after[4]) < RACY_SECONDS * 1e9
    with _LOCK:
        if before == after and not racy:
            _CACHE[key] = entry if len(data) <= MAX_CACHED_BYTES else (after, None, entry[2])
        else:
            _CACHE.pop(key, None)
    return entry


def read_bytes(path):
    return _entry(path)[1]


def read_text(path, encoding='utf-8'):
    """Like ``Path.read_text``: decoded with universal newlines."""
    return _entry(path)[1].decode(encoding).replace('\r\n', '\n').replace('\r', '\n')


def sha256(path):
    key = os.fspath(path)
    with _LOCK:
        cached = _CACHE.get(key)
    if cached is not None and cached[1] is None and cached[0] == stamp(key):
        return cached[2]
    return _entry(path)[2]


def clear():
    with _LOCK:
        _CACHE.clear()
