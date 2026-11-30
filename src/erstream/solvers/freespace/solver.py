# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Model units and the supported free-space screening interval."""
import math

ALPHA = 0.6                    # 1/A, legacy/default screening parameter
COULOMB = 14.399645351950541   # eV A / e^2
ALPHA_RANGE = (0.1, 2.0)       # 1/A; finite supported model screening interval


def check_alpha(alpha):
    """Validate before allocating kernels, tables or pair workspaces."""
    alpha = float(alpha)
    if not math.isfinite(alpha) or not ALPHA_RANGE[0] <= alpha <= ALPHA_RANGE[1]:
        raise ValueError(f'alpha must be finite and in {ALPHA_RANGE} inverse angstrom')
    return alpha


def split_settings(alpha=ALPHA, beta=None, spacing=None, cutoff=None, margin=None):
    """Scale beta/alpha and beta*rc; retain or refine the legacy beta*h.

    Explicit overrides are physical units, as in the legacy API. Their accuracy
    is the caller's responsibility; the defaults retain the legacy error order.
    """
    alpha = check_alpha(alpha)
    scale = alpha / ALPHA
    return (0.25 * scale if beta is None else float(beta),
            (1.0 if alpha == ALPHA else 0.5) / scale if spacing is None else float(spacing),
            12.0 / scale if cutoff is None else float(cutoff),
            10.0 / scale if margin is None else float(margin))
