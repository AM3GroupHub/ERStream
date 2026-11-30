# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Compatibility with the pinned mace-er release (`check_mace_er`) and with older checkpoints."""

from .mace_er_pin import MACE_ER_COMMIT, check_mace_er

__all__ = ["MACE_ER_COMMIT", "check_mace_er"]
