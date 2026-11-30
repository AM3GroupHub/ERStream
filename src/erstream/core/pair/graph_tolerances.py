# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Per-quantity graph/eager diagnostic gates, separate from qualification.

Absolute bounds are the mixed-precision A/B bounds versus FP64. Forces retain a
stricter diagnostic bound: FP32 eps * 3.3 eV/A * sqrt(6) = 9.64e-7 eV/A,
rounded to 1e-6. Six is illustrative, not a measured reduction count or bound.
The graph diagnostic's existing mixed rtol is retained.
"""
MIXED_ATOL = dict(energy_per_atom=1e-5, forces=1e-6, stress=1e-5,
                  raw_charge=1e-4, charge=1e-4, born=1e-5)


def comparison_tolerances(precision, quantity):
    if quantity not in MIXED_ATOL:
        raise ValueError(f'unknown graph diagnostic quantity: {quantity}')
    if precision == 'mixed':
        return dict(rtol=3e-5, atol=MIXED_ATOL[quantity])
    if precision == 'fp64':
        return dict(rtol=1e-10, atol=1e-12)
    raise ValueError(f'unknown graph diagnostic precision: {precision}')
