# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Explicit, model-preserving PME refinement candidates for qualification.

Never changes the screening alpha, boundary condition or spline order. Upward
rounding is a candidate, not a guarantee of monotonic E/F/stress error reduction.
"""

import math

import numpy as np

from deepmd_lr.lr.term import system_mesh


def refined_reciprocal_settings(settings, cell, max_spacing, *, smooth=False):
    """Respect the original mesh floor and bound spacing along cell vectors."""
    if settings.get("method", "pme") != "pme":
        raise ValueError("mesh refinement requires PME")
    if not math.isfinite(max_spacing) or max_spacing <= 0:
        raise ValueError("max spacing must be finite and positive")
    cell = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    if not np.isfinite(cell).all() or abs(np.linalg.det(cell)) == 0:
        raise ValueError("cell must be finite and nonsingular")
    mesh = [
        max(n, math.ceil(length / max_spacing))
        for n, length in zip(
            system_mesh(settings, cell), np.linalg.norm(cell, axis=1), strict=True
        )
    ]
    if smooth:
        for axis, size in enumerate(mesh):
            while True:
                remainder = size
                for factor in (2, 3, 5, 7):
                    while remainder % factor == 0:
                        remainder //= factor
                if remainder == 1:
                    break
                size += 1
            mesh[axis] = size
    return dict(settings, mesh_dimensions=mesh, mesh_spacing=None)
