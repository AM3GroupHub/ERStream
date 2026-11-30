# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Lazy model-family dispatch and the common evaluator contract."""
from .protocol import Evaluator
from .registry import resolve_model

__all__ = ['Evaluator', 'resolve_model']
