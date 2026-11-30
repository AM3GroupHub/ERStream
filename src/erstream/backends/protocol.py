# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Backend-neutral evaluator contract (architecture.md section 5.1).

Calls return (energy in eV, forces in eV/Angstrom). ``forces`` is a stable,
N x 3 device buffer on ``home``, updated in place. ``results`` exposes energy,
force, raw/projected charge and dE/dq, plus requested responses. Retained
snapshots must be independent of reusable scratch. ``born`` is N x 3 x 3 in e
(all nine pair components); a backend may also expose ``born_charge`` as an
alias. Virial is in eV; stress = -virial/volume in eV/Angstrom^3.

``compute_born`` requests every call, ``next_born`` one call; an electric field
also requires Born response. ``set_compute_virial`` enables virial only where
supported. Unsupported capabilities must be refused before device allocation.
``close()`` releases backend resources, including after a failed evaluation.
The model handle is family-specific; consumers must not assume MACE modules.
"""
from typing import Any, Protocol


class Evaluator(Protocol):
    forces: Any
    results: dict
    home: Any
    model: Any
    atype: Any
    n_atoms: int
    calls: int
    rebuilds: int
    cell: Any
    pbc: Any
    volume: float
    cell_version: int
    compute_born: bool
    next_born: bool
    compute_virial: bool
    virial: Any
    efield: Any
    eps_inf: float
    total_charge: float
    head: str | int | None
    charge_sign_setting: float

    def __call__(self, positions: Any) -> tuple[float, Any]: ...
    def masses(self) -> Any: ...
    def set_cell(self, cell: Any) -> None: ...
    def set_cell_device(self, cell: Any) -> None: ...
    def set_compute_virial(self, flag: bool) -> None: ...
    def clear_results(self) -> None: ...
    def close(self) -> None: ...
