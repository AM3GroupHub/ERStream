# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Process-lifetime native registration ownership, shared by every load path."""
from pathlib import Path
from threading import RLock

from .resources import sha256

_LOCK = RLock()
_BY_SHA256 = {}
_NAMESPACES = {}


def load_library_once(library, *, namespace, expected_sha256):
    """Verify even duplicate copies; refuse conflicts before dlopen can abort.

    Retain the first path for ABI inspection: dlopening a copied path would run
    its static Torch registrations again. A failed load poisons its namespace
    because static registration can have partially succeeded before an error.
    """
    import torch
    library = Path(library).resolve(strict=True)
    with _LOCK:
        if sha256(library) != expected_sha256:
            raise ValueError('native library identity mismatch')
        previous = _NAMESPACES.get(namespace)
        if previous is not None and previous != expected_sha256:
            raise ValueError('native namespace already owns a different binary; start a fresh process')
        if previous is not None and expected_sha256 not in _BY_SHA256:
            raise RuntimeError('previous native load failed; start a fresh process')
        loaded = _BY_SHA256.get(expected_sha256)
        if loaded is not None:
            if loaded[0] != namespace:
                raise ValueError('native library digest already owns a different namespace')
            return loaded[1]
        _NAMESPACES[namespace] = expected_sha256
        torch.ops.load_library(str(library))
        if sha256(library) != expected_sha256:
            raise ValueError('native library changed during load')
        _BY_SHA256[expected_sha256] = (namespace, library)
        return library
