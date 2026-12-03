# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Collect the plugin tests only where the DPA4C dependencies are installed.

ERStream's MACE environment cannot import DeePMD-kit or Toolkit-Ops 0.5.0, so a
plain ``pytest`` run there leaves these modules out instead of failing to import.
"""
import importlib.util

if any(importlib.util.find_spec(name) is None for name in ("deepmd", "nvalchemiops")):
    collect_ignore_glob = ["test_*.py"]
