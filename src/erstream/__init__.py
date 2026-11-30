# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""ERStream: tiled single- and multi-GPU execution of long-range interatomic potentials with learned charges.

The engine partitions each force call at the global electrostatic solve. Tiles of the local network run before and after
the solve, on one GPU or spread over the GPUs of one node, and only per-atom scalars cross the partition.
"""

__version__ = "0.1.1.dev0"

from .evaluator import build_evaluator

__all__ = ['build_evaluator', '__version__']
