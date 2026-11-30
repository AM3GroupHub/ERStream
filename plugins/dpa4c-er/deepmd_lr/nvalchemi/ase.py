# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""ASE frontend for the scalable evaluator; isolated systems retain the reference."""

import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.stress import full_3x3_to_voigt_6_stress

from deepmd_lr.ase import LongRangeCalculator
from deepmd_lr.nvalchemi.evaluator import DistributedEvaluator


class EvaluatorCalculator(LongRangeCalculator):
    """Keep the ASE API while executing periodic LR graphs through the evaluator.

    Compression is explicit, as in LongRangeCalculator. Joint mode requires a
    compressed LR model. Cell changes rebuild the evaluator so its PME mesh is
    selected for the new cell; this prioritizes the same boundary semantics as the
    reference calculator. For fast NPT use DistributedEvaluator/Thermo directly.
    """

    def __init__(
        self,
        *args,
        execution="reference",
        assembly_precision="float64",
        neighbor_skin="auto",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.execution = execution
        self.assembly_precision = assembly_precision
        self.neighbor_skin = neighbor_skin
        self._evaluator = None
        self._evaluator_key = None

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        target = self.atoms if atoms is None else atoms
        if target is None:
            raise ValueError("atoms are required")
        if sum(target.pbc) < 2 or not self._has_long_range:
            self._evaluator = self._evaluator_key = None
            return super().calculate(atoms, properties, system_changes)
        Calculator.calculate(self, atoms, properties or ["energy"], system_changes)
        atoms = self.atoms
        self._check_pbc(atoms)
        if self.efield is not None and "stress" in (properties or []):
            raise NotImplementedError("stress under an external field is not supported")
        condition = (
            None
            if self.charge_spin is None
            else tuple(self.charge_spin.detach().cpu().reshape(-1).tolist())
        )
        field = None if self.efield is None else tuple(self.efield.tolist())
        key = (
            tuple(atoms.numbers),
            tuple(atoms.pbc),
            atoms.cell.array.tobytes(),
            condition,
            field,
            self.eps_inf,
            repr(self.charge_filter),
            self.execution,
            self.assembly_precision,
            self.neighbor_skin,
            bool(getattr(self.model, "compute_born", False)),
        )
        if self._evaluator is None or key != self._evaluator_key:
            self._evaluator = DistributedEvaluator(
                self.model,
                self._atom_types(atoms).cpu().numpy(),
                atoms.cell.array,
                devices=[next(self.model.parameters()).device],
                pbc=atoms.pbc,
                charge_spin=condition,
                eps_inf=self.eps_inf,
                efield=self.efield,
                compute_virial=self.efield is None,
                compute_born=bool(getattr(self.model, "compute_born", False)),
                charge_filter=self.charge_filter,
                execution=self.execution,
                assembly_precision=self.assembly_precision,
                skin=self.neighbor_skin,
            )
            self._evaluator_key = key
        ev = self._evaluator
        energy, force = ev(atoms.positions)
        self.results = {
            "energy": energy,
            "free_energy": energy,
            "forces": force.detach().cpu().numpy().copy(),
        }
        for key in (
            "energy_short_range",
            "energy_long_range",
            "born_charge",
            "field_force",
        ):
            if key in ev.results:
                self.results[key] = ev.results[key]
        self.results["charges"] = np.asarray(ev.results["charge"]).copy()
        if ev.stress is not None:
            self.results["stress"] = full_3x3_to_voigt_6_stress(ev.stress)
