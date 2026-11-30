# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Reporting branch selection per charge/composition, using the pinned Pauling table."""
import numpy as np
import torch


# Identical to mace-er d0403b1, mace_er/fitting/charge.py (LGPL-3.0-or-later).
# Keep DPA sessions independent of optional MACE imports.
PAULING_ELECTRONEGATIVITY = {
    1: 2.20,
    3: 0.98,
    4: 1.57,
    5: 2.04,
    6: 2.55,
    7: 3.04,
    8: 3.44,
    9: 3.98,
    11: 0.93,
    12: 1.31,
    13: 1.61,
    14: 1.90,
    15: 2.19,
    16: 2.58,
    17: 3.16,
    19: 0.82,
    20: 1.00,
    22: 1.54,
    24: 1.66,
    25: 1.55,
    26: 1.83,
    27: 1.88,
    28: 1.91,
    29: 1.90,
    30: 1.65,
    31: 1.81,
    32: 2.01,
    33: 2.18,
    34: 2.55,
    35: 2.96,
    37: 0.82,
    38: 0.95,
    47: 1.93,
    53: 2.66,
    55: 0.79,
    56: 0.89,
    79: 2.54,
    82: 2.33,
}

def validate_charge_sign(value):
    """Use the same accepted values and conversion as mace-er."""
    if isinstance(value, str):
        if value != 'auto':
            raise ValueError(f"charge_sign must be 'auto', 1 or -1, got {value!r}")
    elif isinstance(value, bool) or float(value) not in (1.0, -1.0):
        raise ValueError(f"charge_sign must be 'auto', 1 or -1, got {value!r}")
    return value if value == 'auto' else float(value)


class ChargeSign:
    """Correct observations only, after all ranks' native responses are assembled.

    The root owns the global caller-order charge vector in both queue and NCCL
    execution. Its first target mean is therefore already global; no worker
    needs a sign for internal energy/force contractions. Never sign those inputs.
    """
    def __init__(self, setting, numbers, type_order, *, has_long_range, total_charge):
        self.setting = validate_charge_sign(setting)
        self._neutral_indices = None
        if (self.setting == 'auto' and has_long_range
                and len(set(numbers)) >= 2):
            present = [int(z) for z in type_order if int(z) in set(numbers)]
            target = max(present, key=lambda z: PAULING_ELECTRONEGATIVITY.get(z, 0.0))
            self._neutral_indices = np.flatnonzero(np.asarray(numbers) == target)
        self.reset(total_charge)

    def reset(self, total_charge):
        """Discard a resolved decision when the system's total charge changes."""
        self.sign = None if self.setting == 'auto' else self.setting
        self.indices = self._neutral_indices if total_charge == 0.0 else None

    def apply(self, out, inplace=False):
        if out.get('charge') is None:
            return
        if self.sign is None:
            q = out['charge']
            self.sign = (1.0 if self.indices is None else
                         -1.0 if q.index_select(0, torch.as_tensor(self.indices, device=q.device)).mean().item() > 0 else 1.0)
        if self.sign == 1.0:
            return
        for key in ('raw_charge', 'charge', 'dE_dq', 'born', 'born_charge'):
            if out.get(key) is not None:
                if inplace:
                    out[key].mul_(self.sign)     # same arithmetic; caller owns every tensor exclusively
                else:
                    out[key] = out[key] * self.sign

    def metadata(self):
        return dict(charge_sign_setting=self.setting, charge_sign=self.sign)
