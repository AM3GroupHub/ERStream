# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Common fixed-cell contract over the private DPA execution session.

E: eV, F: eV/Angstrom, virial: eV, stress: -virial/V (eV/Angstrom^3).
Raw charges precede total-charge projection; reported charge and pair Born
response are screened by sqrt(eps_inf), following the pinned model plugin.
Born tensors retain every Cartesian pair component in N x 3 x 3, in e.
"""
from copy import deepcopy
from threading import Lock
import weakref

import numpy as np
import torch


FINITE_CHUNK_ELEMENTS = 1 << 22
# Results smaller than this (scalars, 3 x 3 virials) are copied; larger ones are referenced.
SNAPSHOT_COPY_ELEMENTS = 1024


# Per-atom term arrays are opt-in outputs (report_terms); scalar term keys stay.
TERM_ARRAYS = ('atom_energy', 'atom_energy_short_range', 'atom_energy_long_range', 'force_local', 'force_long_range')


def _referenced(value):
    return isinstance(value, torch.Tensor) and value.numel() >= SNAPSHOT_COPY_ELEMENTS


def all_finite(*tensors, chunk=FINITE_CHUNK_ELEMENTS):
    """True when every element is finite, with bounded temporaries and one sync.

    ``torch.isfinite`` on a whole N x 3 x 3 FP64 tensor allocates an |x| copy and
    boolean masks of the same length; at tens of millions of atoms these
    transients set the peak. Chunks of ``chunk`` elements bound them.
    """
    flags = []
    for value in tensors:
        value = value.detach()
        if value.is_contiguous() or value.ndim < 2:
            flat = value.reshape(-1)   # a view for contiguous inputs
            for start in range(0, flat.numel(), chunk):
                flags.append(torch.isfinite(flat[start:start + chunk]).all())
        else:
            # Strided input: chunk along the leading axis, never materialise a full copy.
            rows = max(1, chunk // max(1, value[0].numel()))
            for start in range(0, value.shape[0], rows):
                flags.append(torch.isfinite(value[start:start + rows]).all())
    return bool(torch.stack(flags).all()) if flags else True


class SnapshotResults(dict):
    """Per-call results; device tensors are downloaded only when read.

    Per-atom tensors are held by reference, not cloned: the backend publishes
    fresh tensors on every call (checked by the evaluator), so a retained
    snapshot stays independent of later calls without a second per-atom copy.
    Small tensors (scalars, virials) are copied.
    """
    def __init__(self, values):
        super().__init__({key: (value.detach() if _referenced(value) else value.detach().clone())
                          if isinstance(value, torch.Tensor) else deepcopy(value) for key, value in values.items()})

    def device_storages(self):
        """Storage pointers of the referenced entries not yet downloaded."""
        return {value.untyped_storage().data_ptr() for value in dict.values(self) if _referenced(value)}

    def __getitem__(self, key):
        value = dict.__getitem__(self, key)
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy().copy()
            if value.ndim == 0:
                value = value.item()
            dict.__setitem__(self, key, value)
        return value

    def get(self, key, default=None):
        return self[key] if key in self else default

    def items(self):
        return [(key, self[key]) for key in self]

    def values(self):
        return [self[key] for key in self]


class DPA4CEvaluator:
    """Stable device forces and independent result snapshots; fail closed."""
    model_family = 'dpa4c'
    isolated = slab = False
    charge_sign_setting = 1.0
    cell_version = 0
    efield = None

    def __init__(self, backend, atoms, *, compute_born=False, compute_virial=False, head=None, efield=None):
        self._backend = backend
        self.ev, self.model = backend.evaluator, backend.evaluator.model
        self.home = self.ev.home
        self.n_atoms = len(atoms)
        self.atype = np.array(self.ev.atype, dtype=np.int64, copy=True)
        self._fixed_atype = self.atype.copy()
        self.cell = np.array(atoms.cell.array, dtype=np.float64, copy=True)
        self._fixed_cell = self.cell.copy()
        self.pbc = tuple(bool(p) for p in atoms.pbc)
        self.volume = float(np.linalg.det(self.cell))
        self._masses = atoms.get_masses().copy()
        start = torch.as_tensor(atoms.positions, dtype=torch.float64)
        if self.home.type == 'cuda':
            # Host (pinned) copy: the last geometry is a convenience output, not
            # device state, and costs 24 B/atom of GPU memory otherwise.
            self._positions_store = torch.empty(start.shape, dtype=torch.float64, pin_memory=True)
            self._positions_store.copy_(start)
        else:
            self._positions_store = start.clone()
        # Share the backend's stable force buffer when it has one (the force
        # call returns it), instead of a second N x 3 FP64 array.
        inner = getattr(self.ev, 'forces', None)
        if (isinstance(inner, torch.Tensor) and tuple(inner.shape) == (self.n_atoms, 3)
                and inner.dtype == torch.float64 and inner.device == self.home and inner.is_contiguous()):
            self.forces = inner
        else:
            self.forces = torch.zeros((self.n_atoms, 3), device=self.home, dtype=torch.float64)
        # Every published snapshot still alive (held by a caller): their device
        # storage must never be rewritten by a later call.
        self._published = weakref.WeakValueDictionary()   # id -> snapshot (dicts are unhashable)
        self._force_identity = (self.forces.data_ptr(), id(self.forces))
        self.eps_inf = float(self.ev.eps_inf)
        self._total_charge = float(backend.charge_spin[0])
        self.head = self._fixed_head = head
        self.compute_born, self.next_born = bool(compute_born), False
        from .backend import validate_field
        self.efield = validate_field(efield, compute_virial)
        self.compute_virial = bool(compute_virial)
        self.calls, self.results = 0, {}
        self.virial = self._virial_dev = None
        self.plan = backend.plan
        from erstream.charge_sign import ChargeSign
        self._charge_sign = ChargeSign(getattr(backend, 'options', {}).get('charge_sign', 'auto'), atoms.numbers,
            [z for _, z in sorted(set(zip(self.atype.tolist(), atoms.numbers.tolist())))],
            has_long_range=True, total_charge=self.total_charge)
        self.charge_sign_setting = self._charge_sign.setting
        self.plan.update(self._charge_sign.metadata())
        self.plan['status'] = 'ready'
        self._closed, self._call_lock = False, Lock()

    @property
    def charge_sign(self):
        return self._charge_sign.sign

    @property
    def total_charge(self):
        return self._total_charge

    @total_charge.setter
    def total_charge(self, value):
        if not self._call_lock.acquire(blocking=False):
            raise RuntimeError('concurrent/reentrant DPA charge change is unsupported')
        try:
            changed = float(value) != self._total_charge
            self._backend.set_total_charge(value)
            if changed:
                self._total_charge = float(value)
                self._charge_sign.reset(self._total_charge)
                self.plan.update(self._charge_sign.metadata())
                self.plan.setdefault('execution_receipt', {}).update(self._charge_sign.metadata())
                self.clear_results()
        finally:
            self._call_lock.release()

    @property
    def _positions(self):
        return self._positions_store.to(self.home, copy=True)

    @property
    def positions(self):
        return self._positions

    @property
    def rebuilds(self):
        # The plugin evaluator counts graph rebuilds as ``rebuild_count``.
        value = getattr(self.ev, 'rebuilds', None)
        return getattr(self.ev, 'rebuild_count', 0) if value is None else value

    @property
    def last(self):
        return deepcopy(getattr(self.ev, 'last', {}))

    @property
    def virial_dev(self):
        return self._virial_dev

    @property
    def stress(self):
        return None if self.virial is None else -self.virial.copy() / self.volume

    def masses(self):
        return self._masses.copy()

    def set_cell(self, cell):
        value = np.asarray(cell, dtype=np.float64)
        if value.shape != (3, 3) or not np.array_equal(value, self._fixed_cell):
            raise ValueError('DPA supports a fixed cell; NPT/NPH/cell relaxation are unsupported')

    def set_cell_device(self, cell):
        self.set_cell(cell.detach().cpu().numpy())

    def set_compute_virial(self, flag):
        from .backend import validate_field
        validate_field(self.efield, flag)
        self.compute_virial = bool(flag)
        if not flag:
            self.virial = self._virial_dev = None

    def hessian_vector_product(self, *args, **kwargs):
        raise ValueError('DPA Hessian-vector products are unsupported')

    def clear_results(self):
        self.results = {}
        self.virial = self._virial_dev = None
        with torch.no_grad():
            self.forces.fill_(float('nan'))

    def __call__(self, positions):
        if self._closed:
            raise RuntimeError('DPA evaluator is closed')
        if not self._call_lock.acquire(blocking=False):
            raise RuntimeError('concurrent/reentrant DPA evaluation is unsupported')
        try:
            if self.head != self._fixed_head:
                raise ValueError('DPA selected head changed during the session')
            from .backend import validate_field
            field = validate_field(self.efield, self.compute_virial)
            self.set_cell(self.cell)
            if (self.pbc != (True, True, True) or not np.array_equal(self.atype,self._fixed_atype)
                    or not np.array_equal(self.ev.atype,self._fixed_atype)):
                raise ValueError('DPA atom types or boundary changed during the session')
            if hasattr(self.ev,'cell'):
                self.set_cell(self.ev.cell)
            if self.total_charge != float(self.ev.charge_spin[0]) or self.eps_inf != float(self.ev.eps_inf):
                raise ValueError('DPA charge/screening physics changed during the session')
            if self._force_identity != (self.forces.data_ptr(), id(self.forces)):
                raise RuntimeError('stable force buffer was replaced')
            r = torch.as_tensor(positions, device=self.home, dtype=torch.float64).detach()
            if tuple(r.shape) != (self.n_atoms, 3) or not all_finite(r):
                raise ValueError('positions must be finite N x 3 coordinates')
            # Release this evaluator's previous snapshot before the force call
            # (the backend retires its own map too); a caller-held snapshot
            # stays intact. Results are invalid until the call succeeds.
            self.results = {}
            requested_born = bool(self.compute_born or self.next_born or field is not None)
            self.next_born = False
            # The first fast ABI computes the complete five-output contract.
            # Public toggles select exposed snapshots, not an unqualified ABI.
            self.ev.compute_born = True if self._backend.execution == 'optimized' else requested_born
            self.ev.set_compute_virial(True if self._backend.execution == 'optimized' else self.compute_virial)
            energy, force = self._backend(r)
            if (not isinstance(force,torch.Tensor) or tuple(force.shape) != tuple(self.forces.shape)
                    or force.device != self.home or force.dtype != torch.float64
                    or not np.isfinite(float(energy))):
                raise FloatingPointError('non-finite or invalid DPA output')
            if force is not self.forces:
                self.forces.copy_(force)
            stable = self._persistent_storages() | {force.untyped_storage().data_ptr()}
            # Bypass the dependency's lazy host conversion; keep device values.
            raw = {key: dict.__getitem__(self.ev.results, key) for key in self.ev.results}
            raw['energy'] = float(energy)
            if getattr(self, 'report_terms', False):
                from erstream.reporting import energy_aliases
                energy_aliases(raw)
            else:
                # Not requested: release them now rather than keeping 72 B/atom
                # resident until the next call retires the backend's map.
                inner = self.ev.results if isinstance(self.ev.results, dict) else {}
                for key in TERM_ARRAYS:
                    value = raw.get(key)
                    if isinstance(value, torch.Tensor) and value.ndim:
                        raw.pop(key)
                        inner.pop(key, None)
            if 'charge' not in raw or 'raw_charge' not in raw:
                raise RuntimeError('DPA charge observer did not produce the common charge contract')
            if requested_born:
                born = raw.get('born_charge')
                if not isinstance(born,torch.Tensor) or tuple(born.shape) != (self.n_atoms, 3, 3) or born.dtype != torch.float64:
                    raise RuntimeError('DPA requires all nine pair-BEC components')
                raw['born'] = born
            else:
                raw.pop('born_charge', None)
            # One device reduction and one host sync for the force and every
            # response; the failure path names the offending output.
            responses = [(key, torch.as_tensor(raw[key])) for key in ('charge', 'raw_charge', 'dE_dq', 'born_charge')
                         if key in raw]
            if not all_finite(force, *(value for _, value in responses)):
                if not all_finite(force):
                    raise FloatingPointError('non-finite or invalid DPA output')
                for key, value in responses:
                    if not all_finite(value):
                        raise FloatingPointError('non-finite DPA response: ' + key)
            self._charge_sign.apply(raw)
            if field is not None:
                from erstream.core.born import apply_field
                # The DPA plugin already reports sqrt(eps_inf)-scaled Born tensors.
                # Use unit scaling here so screening is applied exactly once.
                force, _, field_force = apply_field(self.forces, raw['born'], field)
                if not bool(torch.isfinite(force).all()):
                    raise FloatingPointError('non-finite DPA field force')
                self.forces.copy_(force)
                raw['field_force'] = field_force
            runtime = dict(efield=None if field is None else field.tolist(),
                           total_charge=self.total_charge, field_energy='unchanged (force response only)')
            raw.update(runtime)
            self.plan.update(runtime)
            self.plan.setdefault('execution_receipt', {}).update(runtime, **self._charge_sign.metadata())
            raw.update(self._charge_sign.metadata())
            self.plan.update(self._charge_sign.metadata())
            self._virial_dev = None
            if self.compute_virial:
                value = raw.get('virial')
                if value is None or tuple(value.shape) != (3, 3) or not bool(torch.isfinite(value).all()):
                    raise FloatingPointError('invalid DPA virial')
                self._virial_dev = value.detach().clone()
            else:
                raw.pop('virial', None)
            self.virial = None if self._virial_dev is None else self._virial_dev.cpu().numpy().copy()
            # The published force is a per-call tensor, never the stable buffer
            # the integrator reads. Without a field the backend's own fresh
            # force output equals it exactly; otherwise take one copy.
            published = raw.get('force')
            if (field is not None or not isinstance(published, torch.Tensor)
                    or published.shape != self.forces.shape or self._shares_storage(published, stable)):
                published = self.forces.clone()
            raw['force'] = published
            self._check_fresh(raw, stable)
            self.results = SnapshotResults(raw)
            self._published[id(self.results)] = self.results
            self._positions_store.copy_(r)
            self.calls += 1
            self.plan['status'] = 'active'
            return float(energy), self.forces
        except BaseException as error:
            self.plan.update(status='failed',failure=dict(type=type(error).__name__,message=str(error)))
            try:
                self.clear_results()
            finally:
                self.close()
            raise
        finally:
            self._call_lock.release()

    def _persistent_storages(self):
        return {self.forces.untyped_storage().data_ptr()}

    @staticmethod
    def _shares_storage(value, storages):
        return isinstance(value, torch.Tensor) and value.numel() and value.untyped_storage().data_ptr() in storages

    def _check_fresh(self, raw, stable):
        """Refuse a backend that rewrote a published result buffer in place.

        Snapshots hold tensors by reference. While any earlier snapshot is still
        alive (held by a caller), its device storage cannot be reallocated, so a
        shared pointer can only mean in-place reuse. This is detection after the
        fact: the retained values have already changed, so the session fails
        closed. Stable buffers are never published.
        """
        stale = set(stable)
        for previous in list(self._published.values()):
            stale |= previous.device_storages()
        for key, value in raw.items():
            if _referenced(value) and self._shares_storage(value, stale):
                raise RuntimeError('DPA backend reused a published result buffer in place: ' + key)

    def close(self):
        if not self._closed:
            self._closed = True
            if self.plan.get('status') != 'failed':self.plan['status'] = 'closed'
            self._backend.close()
