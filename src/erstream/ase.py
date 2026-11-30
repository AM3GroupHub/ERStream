# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""ASE adapter. Use the native ERStream CLI loop for production MD speed."""
from pathlib import Path

import numpy as np
import torch
from ase.calculators.calculator import Calculator, PropertyNotImplementedError, all_changes
from ase.stress import full_3x3_to_voigt_6_stress

from erstream.evaluator import build_evaluator


class ERStreamCalculator(Calculator):
    """Reuse a tiled evaluator across ASE calls; options forward to build_evaluator.

    ``born`` is the native pair response, flattened to (N, 9), in row-major
    order. Charges use ``charge_sign="auto"`` by default; explicit +1/-1 selects a branch.
    Stress is available only with three periodic axes and no electric field.
    Device/host transfers make ASE slower than the native CLI MD loop.
    """
    implemented_properties = ['energy', 'free_energy', 'forces', 'stress', 'charges', 'born']

    def __init__(self, model_path, *, charge_sign="auto", **evaluator_kwargs):
        super().__init__()
        self.model_path = model_path
        from erstream.charge_sign import validate_charge_sign
        self.evaluator_kwargs = dict(evaluator_kwargs, charge_sign=validate_charge_sign(charge_sign))
        self.evaluator = None
        self._signature = None
        self._charge = None
        if evaluator_kwargs.get('report_terms', False):
            from erstream.reporting import ENERGY_KEYS, FORCE_KEYS
            self.implemented_properties = list(self.implemented_properties) + list(ENERGY_KEYS)
            if evaluator_kwargs.get('report_force_terms', False):
                self.implemented_properties += list(FORCE_KEYS)

    def check_state(self, atoms, tol=1e-15):
        changes = super().check_state(atoms, tol)
        # ASE's standard state check does not include atoms.info.
        if self._charge != self._total_charge(atoms):
            changes.append('total_charge')
        return changes

    @staticmethod
    def _total_charge(atoms):
        info = atoms.info
        if 'charge' in info and 'total_charge' in info and info['charge'] != info['total_charge']:
            raise ValueError('charge and total_charge disagree')
        return float(info.get('total_charge', info.get('charge', 0.0)))

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        atoms = self.atoms
        properties = properties or ['energy']
        if 'stress' in properties and (not all(atoms.pbc) or self.evaluator_kwargs.get('efield') is not None):
            raise PropertyNotImplementedError('stress requires 3D periodic boundaries and no electric field')
        signature = (tuple(atoms.numbers), tuple(atoms.pbc))
        charge = self._total_charge(atoms)
        if self.evaluator is None or signature != self._signature:
            self.close()
            opts = dict(self.evaluator_kwargs)
            # Stress can be requested after a force-only call. Reserve its
            # workspace up front so changing properties never invalidates the
            # original memory admission or requires an evaluator rebuild.
            if all(atoms.pbc) and opts.get('efield') is None:
                opts['compute_virial'] = True
            self.evaluator = build_evaluator(self.model_path, atoms, **opts)
            self._signature = signature
        ev = self.evaluator
        if not np.array_equal(atoms.cell.array, ev.cell):
            if ev.isolated:
                # A cluster's cell is metadata; its open solve ignores it.
                ev.cell = atoms.cell.array.copy()
                ev.volume = float(abs(np.linalg.det(ev.cell)))
            else:
                ev.set_cell(atoms.cell.array)
        ev.total_charge = charge  # Validate runtime conditions and reset the reporting sign.
        self._charge = charge
        ev.set_compute_virial('stress' in properties or self.evaluator_kwargs.get('compute_virial', False))
        ev.next_born = 'born' in properties
        try:
            energy, force = ev(torch.as_tensor(atoms.positions, dtype=torch.float64, device=ev.home))
        except BaseException:
            if getattr(ev,'model_family','mace') == 'dpa4c':self.close()
            raise
        self.results = dict(energy=energy, free_energy=energy,
                            forces=force.detach().cpu().numpy().copy())
        if self.evaluator_kwargs.get('report_terms', False):
            from erstream.reporting import ENERGY_KEYS, FORCE_KEYS
            for key in ENERGY_KEYS + FORCE_KEYS:
                if key in ev.results:
                    value = np.asarray(ev.results[key])
                    self.results[key] = value.item() if value.ndim == 0 else value.copy()
        if ev.results['charge'] is not None:
            self.results['charges'] = np.asarray(ev.results['charge']).copy()
        if ev.stress is not None:
            self.results['stress'] = full_3x3_to_voigt_6_stress(ev.stress)
        if 'born' in ev.results:
            self.results['born'] = np.asarray(ev.results['born']).reshape(len(atoms), 9).copy()

    def hessian_vector_product(self, v, atoms=None, **kwargs):
        """H v at the supplied (or last evaluated) ASE geometry, in eV/A^2."""
        family=self.evaluator_kwargs.get('model_family','auto')
        if self.evaluator is not None:
            family=getattr(self.evaluator,'model_family','mace')
        elif family=='auto' and Path(self.model_path).is_file():
            from erstream.backends.registry import resolve_model
            family=resolve_model(self.model_path)[1]
        if family=='dpa4c':raise ValueError('DPA Hessian-vector products are unsupported')
        atoms = self.atoms if atoms is None else atoms
        if atoms is None:
            raise ValueError('supply atoms or evaluate the calculator first')
        self.get_property('forces', atoms)
        return self.evaluator.hessian_vector_product(v, **kwargs).cpu().numpy()

    def close(self):
        ev, self.evaluator = self.evaluator, None
        self._signature = None
        self.results = {}
        if ev is not None:
            ev.close()

    def __del__(self):
        if getattr(self, 'evaluator', None) is not None:
            self.close()
