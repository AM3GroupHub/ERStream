# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Skip Triton-kernel tests in CPU-only environments without Triton."""
import importlib.util

try:
    _HAVE_TRITON = importlib.util.find_spec("triton") is not None
except ImportError:  # broken or blocked installation
    _HAVE_TRITON = False

collect_ignore = [] if _HAVE_TRITON else ["test_lr_fused_spectrum.py"]
