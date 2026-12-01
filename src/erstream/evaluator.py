# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Periodic variable-cell evaluator implementing the mace-er integrator contract."""
import hashlib
from pathlib import Path

import numpy as np
import torch
import threading
import time

_PME_LOCK = threading.RLock()

from erstream.backends.session import hook_ownership
from erstream.models import ModelSpec
from erstream.backends.registry import resolve_model


def resolve_devices(devices):
    if devices == 'all':
        ids = list(range(torch.cuda.device_count()))
    elif isinstance(devices, int):
        ids = list(range(devices))
    elif isinstance(devices, (list, tuple)):
        ids = list(devices)
    else:
        raise ValueError('devices must be all, a positive count, or a list')
    out = [str(torch.device(f'cuda:{d}' if isinstance(d, int) else d)) for d in ids]
    out = ['cuda:0' if d == 'cuda' else d for d in out]
    if not out or len(set(out)) != len(out):
        raise ValueError('devices must contain distinct devices')
    if len(out) > 1 and any(not d.startswith('cuda:') for d in out):
        raise ValueError('multiple devices require CUDA')
    return out


class ERStreamEvaluator:
    def __init__(self, engine, atoms, backend, *, compute_born=False, charge_sign="auto", head=None, mesh_spacing_tolerance=0.1):
        self.ev, self.model = backend, engine
        self.report_terms = getattr(backend, 'report_terms', False)
        self.report_force_terms = getattr(backend, 'report_force_terms', False)
        self.home = next(engine.model.parameters()).device
        self.n_atoms = len(atoms)
        lookup = {int(z): i for i, z in enumerate(engine.model.atomic_numbers)}
        self.atype = np.array([lookup[int(z)] for z in atoms.numbers])
        self.cell = np.array(atoms.cell.array, dtype=np.float64)
        self.pbc = tuple(bool(x) for x in atoms.pbc)
        self.volume = float(abs(np.linalg.det(self.cell)))
        self._masses = atoms.get_masses().copy()
        self.forces = torch.zeros((len(atoms), 3), dtype=torch.float64, device=self.home)
        # Single-device periodic Born pass 2 accumulates directly into this array (no staging copy).
        backend.force_target = self.forces
        self.calls, self.results = 0, {}
        self.virial, self.compute_virial = None, False
        self.efield, self.eps_inf = backend.efield, backend.eps_inf
        self.total_charge, self.head = backend.total_charge, head
        from erstream.charge_sign import ChargeSign
        backend._charge_sign = ChargeSign(charge_sign, atoms.numbers, engine.model.atomic_numbers,
            has_long_range=getattr(engine, 'has_long_range', True), total_charge=self.total_charge)
        self.charge_sign_setting = backend.charge_sign_setting = backend._charge_sign.setting
        self.cell_version = 0
        self.compute_born, self.next_born = bool(compute_born), False
        self.plan = None
        self._initial_cell = self.cell.copy()
        self.mesh_spacing_tolerance = float(mesh_spacing_tolerance)
        self._virial_dev = None
        self.isolated = not any(self.pbc)
        self.slab = sum(self.pbc) == 2
        # Geometry of the last evaluation. On CUDA it is kept in pinned host memory (filled by an asynchronous
        # copy on the compute stream), so it costs no device memory; `positions` returns a device tensor.
        start = torch.as_tensor(atoms.positions, dtype=torch.float64)
        if self.home.type == 'cuda':
            self._positions_store = torch.empty(start.shape, dtype=torch.float64, pin_memory=True)
            self._positions_store.copy_(start)
        else:
            self._positions_store = start.clone()

    @property
    def _positions(self):
        """Geometry of the last evaluation on the evaluator's device (a fresh tensor)."""
        return self._positions_store.to(self.home, copy=True)

    @property
    def total_charge(self):
        return self.ev.total_charge

    @total_charge.setter
    def total_charge(self, value):
        changed = float(value) != self.ev.total_charge
        self.ev.total_charge = value
        if changed:
            self.clear_results()

    @property
    def charge_sign(self):
        return self.ev._charge_sign.sign

    @property
    def positions(self):
        """Current Cartesian geometry, as an independent FP64 tensor."""
        return self._positions

    def hessian_vector_product(self, v, method='fd', *, step=1e-3, require_fp64=True):
        """Fixed-cell H v in eV/A^2; Richardson force differences at step and step/2.

        Evaluate the reference geometry once before using this method. ``step``
        is the Euclidean displacement length in A, independent of v's norm.
        Public results, geometry, counters and topology are preserved.
        """
        from erstream.vibrations import finite_difference_hvp
        with hook_ownership('mace'), _PME_LOCK:
            return finite_difference_hvp(self, v, method=method, step=step, require_fp64=require_fp64)

    @property
    def last(self):
        return self.ev.last

    @property
    def rebuilds(self):
        return self.ev.rebuilds

    def masses(self):
        return self._masses.copy()

    @property
    def virial_dev(self):
        return self._virial_dev

    @property
    def stress(self):
        return None if self.virial is None else -self.virial / self.volume

    def set_cell(self, cell):
        cell = np.asarray(cell, dtype=np.float64).reshape(3, 3)
        if self.isolated:
            raise ValueError('cell changes require periodic boundaries')
        if self.slab:
            from erstream.core.slab import prepare_slab
            _, padded = prepare_slab(torch.zeros((1, 3)), cell, self.pbc,
                open_axis_length=self.ev.slab_open_axis_length)
            cell = padded.numpy()
        if not np.isfinite(cell).all() or np.linalg.det(cell) <= 0:
            raise ValueError('cell must be finite, right-handed and non-degenerate')
        # Singular values bound spacing drift under arbitrary shear/rotation.
        stretches = np.linalg.svd(np.linalg.solve(self._initial_cell, cell), compute_uv=False)
        if getattr(self.model, 'has_long_range', True) and np.max(np.abs(stretches - 1)) > self.mesh_spacing_tolerance:
            raise ValueError('fixed PME mesh spacing drift exceeds mesh_spacing_tolerance')
        if not np.array_equal(cell, self.cell):
            self.cell = cell.copy()
            self.volume = float(np.linalg.det(cell))
            self.ev.cell = torch.as_tensor(cell, dtype=torch.float64, device=self.home).clone()
            self.cell_version += 1
            self.clear_results()

    def set_cell_device(self, cell):
        self.set_cell(cell.detach().cpu().numpy())

    def set_compute_virial(self, flag):
        if flag and self.slab:
            raise ValueError('virial requires 3D periodic boundaries: pinned mace-er does not define slab stress')
        if flag and (self.efield is not None or self.isolated):
            raise ValueError('virial requires periodic boundaries and no electric field')
        self.compute_virial = self.ev.compute_virial = bool(flag)
        if not flag:
            self.virial = self._virial_dev = None

    def clear_results(self):
        self.results = {}
        self.virial = self._virial_dev = None
        self.forces.fill_(float('nan'))

    def __call__(self, positions):
        r = positions.detach().to(device=self.home, dtype=torch.float64).reshape(self.n_atoms, 3)
        if not bool(torch.isfinite(r).all()):
            raise FloatingPointError('non-finite positions')
        if self.slab:
            from erstream.core.slab import prepare_slab
            r, _ = prepare_slab(r, self.cell, self.pbc, cutoff=self.model.get_rcut() + self.ev.skin)
        self.results = {}
        self.ev.results = {}
        born = self.compute_born or self.next_born or self.efield is not None
        self.next_born = False
        if born and not self.model.has_long_range:
            raise ValueError('short-range models do not support Born charges or electric fields')
        self.ev.born = 'pair' if born else None
        # LongRangeEnergy resolves a module-global reciprocal function. Scope the
        # snapshot's replacement to this force call so multiple live evaluators
        # cannot route a single-device solve into another evaluator's collectives.
        if not getattr(self.model, 'has_long_range', True):
            with hook_ownership('mace'):
                energy, force = self.ev(r)
        else:
            import mace_er.lr.term as term_module
            from erstream.solvers.lean_pme import lean_pme_reciprocal_space
            with hook_ownership('mace'), _PME_LOCK:
                previous = term_module.pme_reciprocal_space
                term_module.pme_reciprocal_space = getattr(self.ev, '_pme_callable', lean_pme_reciprocal_space)
                try:
                    energy, force = self.ev(r)
                finally:
                    term_module.pme_reciprocal_space = previous
        self._virial_dev = self.ev.results.get("virial") if self.compute_virial else None
        if not bool(torch.isfinite(force).all()) or not bool(torch.isfinite(torch.as_tensor(energy))):
            raise FloatingPointError('non-finite model output')
        self.virial = None if self._virial_dev is None else self._virial_dev.detach().cpu().numpy().copy()
        if self._virial_dev is not None and not bool(torch.isfinite(self._virial_dev).all()):
            raise FloatingPointError('non-finite virial')
        if force is not self.forces:
            self.forces.copy_(force)
        # mace-er's integrators read results as host arrays; _LazyNumpy keeps them on the device until read.
        from mace_er.nvalchemi.evaluator import _LazyNumpy
        self.results = _LazyNumpy(dict(self.ev.results, energy=float(energy), force=self.forces))
        self.calls += 1
        # Same stream as the computation: ordered before any later in-place update of the caller's positions.
        self._positions_store.copy_(r, non_blocking=self._positions_store.is_pinned())
        return float(energy), self.forces

    def close(self):
        if hasattr(self.ev, 'close'):
            self.ev.close()


def _build_mace_evaluator(model_path, atoms, *, devices='all', precision='mixed', tiles=0, skin=2.0,
                    compute_born=False, report_terms=False, report_force_terms=False, charge_sign='auto', cueq=True, head=None, response='auto', efield=None, pair_schedule='auto',
                    eps_inf=1.0, mesh_spacing=None, mesh_policy='auto', pme_chunk_bytes=None, spline_order=6, solver_kwargs=None, warmup=True,
                    planner='auto', probe_calls=3, min_atoms_per_gpu=None, response_per_atom_bytes=None,
                    measured_tile_times=None, objective='latency', compute_virial=False, mesh_spacing_tolerance=0.1, topology_backend="auto", topology="stored", memory_probe=True, memory_model=None, bucket_policy="auto", observe_tiles=False, kernels=None, execution_schedule="auto", tile_shape="grid", owners_per_tile=None, cuda_graphs=None, model_family='auto'):
    if planner not in ('auto', 'model', 'probe'):
        raise ValueError('planner must be auto/model/probe')
    if isinstance(kernels, str) and kernels == 'none':
        kernels = {}
    from erstream.core.pair.compact import SCHEDULES
    if execution_schedule not in SCHEDULES:
        raise ValueError('execution_schedule must be auto, general or compact')
    # 'auto' resolves after the model is loaded (compact when eligible, else general).
    # Until then it is admitted wherever general is: auto never selects compact where
    # compact would be refused.
    requested_schedule = execution_schedule
    if execution_schedule == 'auto':
        execution_schedule = 'general'
    from erstream.core.tile_shapes import validate as validate_tile_shape
    owners_per_tile = validate_tile_shape(tile_shape, owners_per_tile, tiles)
    if tile_shape != 'grid' and sum(atoms.pbc) != 3:
        raise ValueError(f"tile_shape={tile_shape!r} requires fully periodic boundaries; use tile_shape='grid'")
    explicit_tiles = bool(tiles) or owners_per_tile is not None
    from erstream.reporting import validate_reporting
    validate_reporting(report_terms, report_force_terms)
    if report_terms and execution_schedule == 'compact':
        raise ValueError('report_terms does not support compact execution: per-atom LR storage is discarded')
    if report_force_terms and (len(resolve_devices(devices)) > 1 or efield is not None
                               or cuda_graphs or execution_schedule != 'general' or kernels):
        raise ValueError('report_force_terms requires single-device general eager execution without field or optional kernels')
    from erstream.charge_sign import validate_charge_sign
    charge_sign = validate_charge_sign(charge_sign)
    from erstream.core.pair.method import canonical
    pair_schedule = canonical(pair_schedule)
    if precision == 'fp32' and execution_schedule != 'general':
        raise ValueError('experimental fp32 requires general execution_schedule')
    from erstream.core.born import SYMMETRIC_U
    from erstream.core.pair.cuda_graphs import enabled as graphs_enabled
    from erstream.core.pair.launches import validate_request as validate_launches
    validate_launches(execution_schedule, tiles, compute_born)
    if cuda_graphs is not None and type(cuda_graphs) is not bool:
        raise ValueError('cuda_graphs must be bool or None')
    cuda_graphs = graphs_enabled() if cuda_graphs is None else cuda_graphs
    if report_force_terms and cuda_graphs:
        raise ValueError('report_force_terms does not support CUDA graphs')
    if kernels is not None and not isinstance(kernels, dict):
        raise ValueError('kernels requires an option mapping or "none"')
    if kernels and 'compiled_epilogues' in kernels:
        from erstream.models.compiled_epilogues import validate_request as validate_epilogues
        validate_epilogues(execution_schedule, cuda_graphs)
    if kernels and set(kernels) - {'compiled_epilogues', 'radial'} and not explicit_tiles:
        raise ValueError('kernels: explicit tiles required for kernels other than radial/compiled_epilogues')
    if topology_backend not in ('auto', 'torch', 'triton'):
        raise ValueError('unknown topology_backend')
    from erstream.core.tiles import TOPOLOGY_STORAGE
    if topology not in TOPOLOGY_STORAGE:
        raise ValueError(f'topology must be one of {TOPOLOGY_STORAGE}')
    if topology == 'stream' and len(resolve_devices(devices)) != 1:
        raise ValueError('topology=stream requires one device')
    if not 0 < mesh_spacing_tolerance < 1:
        raise ValueError('mesh_spacing_tolerance must be between zero and one')
    from erstream.solvers import mesh_policy as mesh_policies
    if pme_chunk_bytes is not None:
        from erstream.solvers.lean_pme import chunk_budget
        with chunk_budget(pme_chunk_bytes):
            pass
        if len(resolve_devices(devices)) != 1:
            raise ValueError('pme_chunk_bytes applies to single-device periodic execution')
    mesh_policy = mesh_policies.validate(mesh_policy)
    if mesh_policy not in ('spacing', 'auto') and sum(atoms.pbc) != 3:
        raise ValueError('mesh_policy model/reference_cell requires 3D periodic boundaries')
    if mesh_spacing is not None and not (np.isfinite(mesh_spacing) and mesh_spacing > 0):
        raise ValueError('mesh_spacing must be positive')
    if compute_virial and sum(atoms.pbc) == 2:
        raise ValueError('virial requires 3D periodic boundaries: pinned mace-er does not define slab stress')
    if compute_virial and (not all(atoms.pbc) or efield is not None):
        raise ValueError('virial requires periodic boundaries and no electric field')
    slab = sum(atoms.pbc) == 2
    if sum(atoms.pbc) == 1:
        raise ValueError('two open axes (wire boundaries) are unsupported')
    periodic = any(atoms.pbc)
    slab_length = None
    if slab:
        opts = dict(solver_kwargs or {})
        slab_length = opts.pop('slab_open_axis_length', None)
        if opts:
            raise ValueError('slab solver_kwargs only accepts slab_open_axis_length')
        atoms = atoms.copy()
    if not len(atoms) or skin < 0 or response not in ('auto', 'recompute', 'retain'):
        raise ValueError('invalid atoms, skin, tiles or response mode')
    from erstream.runtime import configure_caches, check_spawn_guard
    devs = resolve_devices(devices)
    if kernels and 'segment_sum' in kernels:
        if len(devs) != 1 or slab:
            raise ValueError('segment_sum: single-device periodic or open boundaries required')
    configure_caches(devs[0])
    if execution_schedule == 'compact' and (len(devs) != 1 or slab or efield is not None):
        raise ValueError('compact execution requires single-device non-slab boundaries and no electric field')
    if len(devs) > 1:
        check_spawn_guard()
    requested_response=response
    requested_bucket_policy=bucket_policy
    if compute_virial:
        if response=='auto':
            response='recompute'
        if bucket_policy=='auto':
            bucket_policy='legacy'
    if bucket_policy not in ('auto','legacy','geometric'):
        raise ValueError('invalid bucket_policy')
    selected_speed=dict(bucket_policy='legacy',speed_headroom=.8,retain_admitted=False)
    # Resolve the default only with the evaluator's execution options in hand.
    # Load a model without optional kernels first so model eligibility/signatures describe the
    # converted, frozen checkpoint, then give every subsequent loader the same
    # explicit configuration (including workers and planner reloads).
    default_reason = 'explicit kernels' if kernels else 'kernels disabled'
    if kernels is None:
        default_reason = next((reason for blocked, reason in (
            (bool(cuda_graphs), 'cuda_graphs enabled'),
            (report_force_terms, 'report_force_terms requested'),
        ) if blocked), None)
    spec = ModelSpec(str(model_path), precision, cueq, head, kernels={} if kernels is None else kernels, family=model_family)
    engine, meta = spec.load(devs[0])
    kernels_defaulted = False
    base_signature = None
    if default_reason is None and not hasattr(engine, 'model'):
        default_reason = 'engine has no MACE model'
    kernels_default = dict(reason=default_reason)
    if default_reason is None:
        from erstream.models.kernels import resolve_kernels
        from erstream.core.pair.method import resolve as resolve_method
        # Defaults are keyed on the Z*(pair) method this run resolves (explicit requests included);
        # short-range models carry no Z*(pair) and are validated below.
        method = (resolve_method(engine, pair_schedule)[0] if getattr(engine, 'has_long_range', True)
                  else resolve_method(engine)[0])
        resolved_kernels, kernels_defaulted, kernels_default = resolve_kernels(
            engine.model, precision, None, method=method)
        default_reason = kernels_default['reason']
        if kernels_defaulted:
            base_signature = next(iter(resolved_kernels.values()))['signature']
            spec = ModelSpec(str(model_path), precision, cueq, head, kernels=resolved_kernels, family=model_family)
            del engine
            engine, meta = spec.load(devs[0])
            object.__setattr__(engine.model, '_erstream_base_signature', base_signature)
    applied_kernels = meta.get('kernels_config', {})
    if 'compiled_epilogues' in applied_kernels:
        from erstream.models.compiled_epilogues import validate_request as validate_epilogues
        validate_epilogues(execution_schedule, cuda_graphs)
    if report_force_terms and applied_kernels:
        raise ValueError('report_force_terms requires no optional kernels; use kernels={} to opt out')
    has_lr = bool(getattr(engine, 'has_long_range', True))
    if not has_lr:
        if compute_born or efield is not None:
            raise ValueError('short-range models do not support Born charges or electric fields')
        if len(devs) > 1:
            raise ValueError('short-range multi-GPU execution is not supported')
        if slab:
            raise ValueError('short-range slab execution is not supported')
        if pair_schedule not in ('auto', 'multi_hop') or cuda_graphs or execution_schedule != 'general':
            raise ValueError('short-range models require general execution, pair_schedule auto and no CUDA graphs')
    # The Z*(pair) method is a property of the model architecture (one_hop for receiver-local
    # one-hop models, multi_hop otherwise), resolved once here and passed explicitly to every rank,
    # the memory probe and planner trials. A mode that cannot run it raises; nothing degrades.
    from erstream.core.pair.method import resolve as resolve_method
    resolved_pair_schedule, pair_schedule_reason = resolve_method(engine, pair_schedule)
    if topology == 'stream' and (cuda_graphs or 'segment_sum' in applied_kernels):
        raise ValueError('topology=stream requires cuda_graphs=False and no segment_sum kernel '
                         '(it caches stored tile topology)')
    from erstream.core.pair.compact import resolve as resolve_schedule
    execution_schedule, execution_schedule_reason = resolve_schedule(
        requested_schedule, has_long_range=has_lr, pbc=tuple(atoms.pbc), devices=len(devs), efield=efield,
        charge_filter=getattr(engine, 'trained_charge_filter', None), precision=precision,
        report_terms=report_terms, report_force_terms=report_force_terms,
        pair_schedule=resolved_pair_schedule, cuda_graphs=cuda_graphs)
    if slab:
        from erstream.core.slab import prepare_slab
        r_slab, h_slab = prepare_slab(atoms.positions, atoms.cell.array, tuple(atoms.pbc),
            open_axis_length=slab_length, cutoff=engine.get_rcut() + skin)
        atoms.positions = r_slab.numpy()
        atoms.cell = h_slab.numpy()
    common = dict(total_charge=float(atoms.info.get('total_charge', atoms.info.get('charge', 0.0))),
                  skin=skin, charge_sign=charge_sign, pair_schedule=resolved_pair_schedule, cuda_graphs=cuda_graphs, topology_backend=topology_backend, prune=has_lr, born='pair' if compute_born else None, efield=efield, eps_inf=eps_inf)
    if topology != 'stored':
        common['topology'] = topology
    pme_bytes = 0
    mesh = None
    mesh_record = None
    if periodic and has_lr:
        from erstream.solvers import lean_pme
        mesh, mesh_record = mesh_policies.resolve(mesh_policy, atoms.cell.array, mesh_spacing=mesh_spacing,
                                                  model=getattr(engine, 'model', None), spline_order=spline_order,
                                                  periodic3d=sum(atoms.pbc) == 3)
        pme_bytes = lean_pme.peak_bytes(mesh, compute_virial=compute_virial, chunk_bytes=pme_chunk_bytes)
    report = None
    from erstream.plan.resource import (grid_tuple, generate_candidates, cache_key, checkpoint_hash,
                                        choose, timed_calls, PlannerRefusal)
    if not explicit_tiles:
        props = [torch.cuda.get_device_properties(d) for d in devs]
        from erstream.plan import memory as allocation_model
        checkpoint_sha = checkpoint_hash(model_path)
        calibration_id = allocation_model.calibration_key(checkpoint_sha, precision=precision,
            head=meta.get('head', head), gpu_name=props[0].name, born=compute_born or efield is not None,
            cueq=cueq, boundary='periodic' if periodic else 'open', topology_backend=topology_backend,
            zstar_method=resolved_pair_schedule, kernels=applied_kernels)
        allocation = memory_model or allocation_model.load(calibration_id, len(atoms))
        needs_probe = torch.device(devs[0]).type == 'cuda'
        if needs_probe and (allocation is None or not allocation.get('probe_completed')) and (not memory_probe or planner == 'model'):
            raise PlannerRefusal('unknown checkpoint requires an on-GPU memory calibration probe before automatic execution')
        calibration_error = None
        if (allocation is None or (needs_probe and not allocation.get('probe_completed'))) and memory_probe and planner != 'model':
            try:
                allocation = allocation_model.probe(engine, atoms.positions, atoms.numbers,
                    atoms.cell.array if periodic else None, precision=precision,
                    born=compute_born or efield is not None, topology_backend=topology_backend,
                    pair_schedule=resolved_pair_schedule)
                allocation = dict(allocation, checkpoint_sha256=checkpoint_sha)
                allocation_model.save(calibration_id, allocation)
            except (RuntimeError, ValueError) as exc:
                calibration_error = f'{type(exc).__name__}: {exc}'
                if needs_probe:
                    raise PlannerRefusal('mandatory checkpoint memory calibration failed: '+calibration_error) from exc
                import gc
                gc.collect()
                torch.cuda.empty_cache()
        allocation = dict(allocation or allocation_model.fallback(precision, compute_born or efield is not None),
                          checkpoint_sha256=checkpoint_sha)
        report = generate_candidates(
            atoms.positions, atoms.cell.array if periodic else None,
            long_range=has_lr, objective=objective, available=len(devs), total_memory=[p.total_memory for p in props], gpu_name=props[0].name,
            rc=engine.get_rcut(), hops=engine.receptive_hops, skin=skin, precision=precision,
            pme_bytes=pme_bytes, isolated_kwargs=dict(solver_kwargs or {}, alpha=meta['alpha_inverse_A']) if has_lr else None, slab_axis=list(atoms.pbc).index(False) if slab else None, compute_virial=compute_virial, device=devs[0], min_atoms_per_gpu=min_atoms_per_gpu, force_devices=devices != 'all',
            born=compute_born or efield is not None, response_per_atom_bytes=response_per_atom_bytes,
            measured_tile_times=measured_tile_times,
            available_memory=[torch.cuda.mem_get_info(d)[0] for d in devs], memory_model=allocation, pme_mesh=mesh, topology=topology,
            tile_shape=tile_shape)
        report.update(memory_calibration_key=calibration_id, memory_calibration_error=calibration_error)
        if requested_bucket_policy!='auto' or compute_virial:
            for candidate in report['candidates']:
                candidate['speed_policy']=dict(candidate['speed_policy'],bucket_policy=bucket_policy)
        if response != 'auto':
            for candidate in report['candidates']:
                candidate['feasible'] &= candidate['response']==response
        key = cache_key(props[0].name, checkpoint_sha, 'periodic' if periodic else 'open',
                        len(atoms), 'born' if compute_born or efield is not None else 'forces', precision, devs,
                        memory_model=allocation,requested_response=requested_response,requested_bucket_policy=requested_bucket_policy, objective=objective, cell=atoms.cell.array.tolist(), mesh=list(map(int, mesh)) if mesh is not None else None,
                        spline_order=spline_order, skin=skin, head=head, cueq=cueq, topology_backend=topology_backend,
                        positions_sha256=hashlib.sha256(np.ascontiguousarray(atoms.positions).view(np.uint8)).hexdigest(),
                        planner_source=hashlib.sha256(Path(__file__).read_bytes() +
                            (Path(__file__).parent / 'charge_sign.py').read_bytes() +
                            (Path(__file__).parent / 'plan/resource.py').read_bytes() +
                            (Path(__file__).parent / 'plan/__init__.py').read_bytes()+
                            (Path(__file__).parent / 'plan/speed.py').read_bytes()+
                            (Path(__file__).parent / 'core/buckets.py').read_bytes() +
                            ((Path(__file__).parent / 'core/pair/compact.py').read_bytes() if execution_schedule == 'compact' else b'')).hexdigest(),
                        precision_policy=meta.get('precision_policy'), kernels=applied_kernels, charge_sign=charge_sign,
                        gpu_models=[p.name for p in props], gpu_memory=[p.total_memory for p in props],
                        tile_times=[[list(k), v] for k, v in (measured_tile_times or {}).items()],
                        numbers_sha256=hashlib.sha256(np.ascontiguousarray(atoms.numbers).view(np.uint8)).hexdigest(), solver_kwargs=solver_kwargs, efield=efield,
                        eps_inf=eps_inf, torch_version=torch.__version__, threshold=min_atoms_per_gpu,
                        **(dict(slab_pbc=list(map(bool, atoms.pbc))) if slab else {}),
                        **(dict(pair_schedule=resolved_pair_schedule) if resolved_pair_schedule != 'multi_hop' else {}),
                        **(dict(topology=topology) if topology != 'stored' else {}),
                        **(dict(tile_shape=tile_shape) if tile_shape != 'grid' else {}),
                        **(dict(pme_chunk_bytes=pme_chunk_bytes) if pme_chunk_bytes is not None else {}),
                        **(dict(mesh_policy=mesh_record) if mesh_record is not None and mesh_record['policy'] != 'spacing' else {}),
                        response_per_atom_bytes=response_per_atom_bytes, compute_virial=compute_virial,
                        mesh_spacing_tolerance=mesh_spacing_tolerance, execution_schedule=execution_schedule, cuda_graphs=cuda_graphs)
        def measure(candidate, warmups, calls):
            import os
            previous_profile = os.environ.get('ERS_PROFILE')
            os.environ['ERS_PROFILE'] = '0'
            try:
                try:
                    return measure_unprofiled(candidate,warmups,calls)
                except RuntimeError as exc:
                    if requested_bucket_policy!='auto' or candidate['speed_policy']['bucket_policy']!='geometric' or not any(
                            tag in str(exc).lower() for tag in ('out of memory','oom','memory limit')):
                        raise
                    candidate['speed_policy']=dict(candidate['speed_policy'],bucket_policy='legacy')
                    candidate['bucket_probe_fallback']=str(exc)
                    return measure_unprofiled(candidate,warmups,calls)
            finally:
                if previous_profile is None:
                    os.environ.pop('ERS_PROFILE', None)
                else:
                    os.environ['ERS_PROFILE'] = previous_profile
        def measure_unprofiled(candidate, warmups, calls):
            for dev in devs[:candidate['devices']]:
                torch.cuda.reset_peak_memory_stats(dev)
            trial = build_evaluator(
                model_path, atoms, devices=devs[:candidate['devices']], precision=precision,
                tiles=candidate['grid'] if tile_shape == 'grid' else 0, tile_shape=tile_shape,
                owners_per_tile=candidate.get('owners_per_tile'), skin=skin, compute_born=compute_born, cueq=cueq, head=head,
                response=candidate['response'], pair_schedule=pair_schedule, efield=efield, eps_inf=eps_inf, mesh_spacing=mesh_spacing, mesh_policy=mesh_policy, pme_chunk_bytes=pme_chunk_bytes,
                spline_order=spline_order, solver_kwargs=solver_kwargs, warmup=False, charge_sign=charge_sign,
                execution_schedule=execution_schedule, kernels=kernels, cuda_graphs=cuda_graphs,
                measured_tile_times=measured_tile_times, objective=objective,
                compute_virial=compute_virial, mesh_spacing_tolerance=mesh_spacing_tolerance,
                topology_backend=topology_backend, topology=topology, bucket_policy=candidate['speed_policy']['bucket_policy'], observe_tiles=True, model_family=model_family)
            try:
                samples = timed_calls(trial, atoms, warmups, calls)
                candidate.setdefault('tile_history',getattr(trial.ev,'balance_observed',{}).get('tiles',[]))
                # Root solver allocations can also reside on worker GPUs.
                peaks = trial.ev.gpu_peaks() if hasattr(trial.ev, 'gpu_peaks') else None
                candidate['observed_peaks'] = peaks or {str(trial.home): dict(
                    reserved_bytes=torch.cuda.max_memory_reserved(trial.home))}
                for i, dev in enumerate(trial.planner_devices):
                    reserved = torch.cuda.max_memory_reserved(dev)
                    if peaks:
                        worker = peaks.get(f'worker{i}_cuda{i}', {}) if i else {}
                        reserved += worker.get('reserved_bytes', 0)
                    limit=report['memory_limits_bytes'][i]
                    if candidate['response']=='retain':
                        limit=min(limit,.8*props[i].total_memory)
                    if reserved > limit:
                        raise PlannerRefusal('probe exceeded planner memory limit')
                return samples
            finally:
                trial.close()
                del trial
                import gc
                gc.collect()
                torch.cuda.empty_cache()
        # Do not keep an extra root model resident while probing independent backends.
        import gc
        del engine
        gc.collect()
        torch.cuda.empty_cache()
        report = choose(report, planner=planner, key=key, measure=measure, calls=probe_calls)
        choice = report['choice']
        devs = devs[:choice['devices']]
        response = choice['response']
        if tile_shape == 'grid':
            tiles = choice['grid']
        else:
            owners_per_tile = choice['owners_per_tile']
        selected_speed=choice.get('speed_policy',selected_speed)
        engine, meta = spec.load(devs[0])
        if base_signature is not None:
            object.__setattr__(engine.model, '_erstream_base_signature', base_signature)
    elif response=='auto' or bucket_policy=='auto':
        # Explicit grids retain their recompute capacity path. No new calibration
        # allocation is forced merely to enable an optional speed feature.
        from erstream.plan import memory as allocation_model
        from erstream.plan.speed import calibrated
        allocation=memory_model
        if all(torch.device(d).type=='cuda' for d in devs):
            props=[torch.cuda.get_device_properties(d) for d in devs]
            sha=checkpoint_hash(model_path)
            key=allocation_model.calibration_key(sha,precision=precision,head=meta.get('head',head),
                gpu_name=props[0].name,born=compute_born or efield is not None,cueq=cueq,
                boundary='periodic' if periodic else 'open',topology_backend=topology_backend,
                zstar_method=resolved_pair_schedule,kernels=applied_kernels)
            allocation=allocation or allocation_model.load(key, len(atoms))
            if not calibrated(allocation) and memory_probe:
                try:
                    allocation=allocation_model.probe(engine,atoms.positions,atoms.numbers,
                        atoms.cell.array if periodic else None,precision=precision,
                        born=compute_born or efield is not None,topology_backend=topology_backend,
                        pair_schedule=resolved_pair_schedule)
                    allocation=dict(allocation, checkpoint_sha256=sha)
                    allocation_model.save(key,allocation)
                except (RuntimeError,ValueError) as exc:
                    # A manual grid keeps its frozen recompute path if an
                    # optional speed-calibration probe fails.
                    selected_speed['probe_error']=str(exc)
                import gc
                gc.collect()
                torch.cuda.empty_cache()
            if calibrated(allocation):
                fixed=generate_candidates(atoms.positions,atoms.cell.array if periodic else None,
                    long_range=has_lr,available=len(devs),force_devices=True,total_memory=[p.total_memory for p in props],
                    gpu_name=props[0].name,rc=engine.get_rcut(),hops=engine.receptive_hops,skin=skin,
                    precision=precision,pme_bytes=pme_bytes,pme_mesh=mesh, slab_axis=list(atoms.pbc).index(False) if slab else None,isolated_kwargs=dict(solver_kwargs or {}, alpha=meta['alpha_inverse_A']) if has_lr else None,
                    born=compute_born or efield is not None,memory_model=allocation,
                    grids=[grid_tuple(tiles)] if tile_shape == 'grid' else None,
                    owner_counts=[owners_per_tile] if tile_shape != 'grid' else None,
                    compute_virial=compute_virial,device=devs[0],topology=topology,tile_shape=tile_shape)
                if fixed['candidates']:
                    candidate=next(c for c in fixed['candidates'] if c['response']=='retain' and c['feasible']) if any(
                        c['response']=='retain' and c['feasible'] for c in fixed['candidates']) and requested_response=='auto' else next(
                        c for c in fixed['candidates'] if c['response']==('recompute' if requested_response=='auto' else requested_response))
                    response=candidate['response']
                    selected_speed=candidate['speed_policy']
                    report=dict(choice=candidate,explicit=True,candidates=fixed['candidates'],probe_timings=[],cache_hit=False,
                                memory_model=allocation)
        if response=='auto':
            response='recompute'
    if tile_shape == 'grid':
        grid = grid_tuple(tiles)
        if np.prod(grid) < len(devs):
            raise ValueError('tile product must be at least the device count')
    else:
        from erstream.core.tile_shapes import tile_count
        grid = (1, 1, 1)
        if tile_count(len(atoms), owners_per_tile) < len(devs):
            raise ValueError('owners_per_tile must give at least one tile per device')
    bucket_policy=selected_speed['bucket_policy'] if requested_bucket_policy=='auto' and not compute_virial else bucket_policy
    selected_speed=dict(selected_speed,bucket_policy=bucket_policy,bucket_override=requested_bucket_policy!='auto')
    common.update(tiles_per_axis=grid,tile_shape=tile_shape,owners_per_tile=owners_per_tile,single_forward=response=='retain',bucket_policy=bucket_policy,observe_tiles=observe_tiles)
    cfg = dict(spec=spec.as_dict(), devices=devs, cuda_graphs=cuda_graphs)
    if slab:
        cfg['slab_axis'] = list(atoms.pbc).index(False)
    if periodic and not has_lr:
        from erstream.core.periodic import TiledPeriodic
        backend = TiledPeriodic(engine, meta, atoms.cell.array, lr_term=None, **common)
    elif periodic:
        import mace_er.lr.term as term_module
        from mace_er.lr.term import LongRangeEnergy
        from erstream.core.periodic import TiledPeriodic
        if not hasattr(term_module, '_LEAN_PME_STOCK'):
            lean_pme.install(term_module)
        term = LongRangeEnergy(alpha=meta['alpha_inverse_A'], method='pme', mesh_dimensions=mesh,
                               spline_order=spline_order).to(devs[0])
        if slab:
            from erstream.core.periodic import MaceTermAdapter
            from erstream.core.slab import SlabTerm
            term = SlabTerm(MaceTermAdapter(term), list(atoms.pbc).index(False))
        if len(devs) > 1:
            from erstream.multigpu.periodic import ProcTiledPeriodic, install_dist_pme
            backend = ProcTiledPeriodic(engine, meta, atoms.cell.array, lr_term=term, gpus=len(devs), cfg=cfg,
                                        comm='nccl', **common)
            try:
                backend._pme_callable = install_dist_pme(backend, mesh, meta['alpha_inverse_A'], spline_order)
            except BaseException:
                backend.close()
                raise
        else:
            backend = TiledPeriodic(engine, meta, atoms.cell.array, lr_term=term, **common)
    else:
        if len(devs) > 1:
            from erstream.multigpu.isolated import ProcTiledIsolated2
            backend = ProcTiledIsolated2(engine, meta, gpus=len(devs), cfg=cfg, comm='nccl',
                                         solver_kwargs=solver_kwargs, **common)
        else:
            from erstream.core.tiled import TiledIsolated
            backend = TiledIsolated(engine, meta, solver_kwargs=solver_kwargs, **common)
    from erstream.core.pair.compact import configure as configure_execution
    configure_execution(backend, execution_schedule, periodic=periodic, slab=slab, devices=len(devs))
    if slab:
        backend.slab_axis = list(atoms.pbc).index(False)
        backend.slab_open_axis_length = slab_length
    try:
        backend.tile_cost_history={m['key']:dict(m,cost=m.get('seconds') or (m['owners']+m['nodes']+m['edges']/32.)) for m in (report or {}).get('choice',{}).get('tile_history',[])}
        backend.measured_tile_times = (measured_tile_times or {}).get(grid)
        backend.report_terms = report_terms
        backend.pme_chunk_bytes = pme_chunk_bytes
        backend.report_force_terms = report_force_terms
        backend.set_numbers(atoms.numbers)
        ev = ERStreamEvaluator(engine, atoms, backend, compute_born=compute_born, charge_sign=charge_sign, head=head,
                               mesh_spacing_tolerance=mesh_spacing_tolerance)
        ev.set_compute_virial(compute_virial)
        ev.model_family = meta.get('model_family', model_family)
        ev.planner_devices = devs
        ev.plan = report or dict(choice=dict(grid=list(grid), devices=len(devs), response=response),
                                 explicit=True, candidates=[], probe_timings=[], cache_hit=False)
        ev.plan.update(backend._charge_sign.metadata())
        ev.plan['model_family'] = ev.model_family
        ev.plan.update(execution_schedule=execution_schedule, requested_execution_schedule=requested_schedule,
                       execution_schedule_reason=execution_schedule_reason, tile_shape=tile_shape,
                       cuda_graphs=cuda_graphs, symmetric_u=SYMMETRIC_U)
        ev.plan['choice']['tile_shape'] = tile_shape
        if tile_shape != 'grid':
            ev.plan['choice'].update(grid=None, owners_per_tile=owners_per_tile)
        ev.plan.update(long_range=has_lr, alpha_inverse_A=meta['alpha_inverse_A'],
                       no_long_range_reason=meta.get('no_long_range_reason'))
        if not has_lr:
            ev.plan['short_range_notes'] = ['No electrostatic solver; charge outputs are None; owner pruning disabled.']
        ev.plan.update(kernels=meta.get('kernels', {}),
                       kernels_config=meta.get('kernels_config', {}),
                       kernels_defaulted=kernels_defaulted,
                       kernels_default_reason=default_reason,
                       kernels_default=kernels_default)
        ev.plan['precision_policy'] = meta.get('precision_policy', {'requested': precision})
        ev.plan['choice']['speed_policy']=selected_speed
        backend.plan_sink=ev.plan
        if compute_virial:
            ev.plan['auto_speed_scope']='virial/NPT keeps legacy auto policy for checkpoint bit identity'
        ev.plan.update(zstar_method=resolved_pair_schedule, zstar_method_reason=pair_schedule_reason,
                       pair_schedule=resolved_pair_schedule, requested_pair_schedule=pair_schedule,
                       pair_schedule_reason=pair_schedule_reason, response=response,requested_response=requested_response,single_forward=response=='retain',
                       bucket_policy=bucket_policy,speed_policy=selected_speed,
                       predicted_imbalance=ev.plan['choice'].get('predicted_imbalance'),
                       compute_virial=bool(compute_virial), mesh_dimensions=mesh, mesh_policy=mesh_record, topology=topology, pme_chunk_bytes=pme_chunk_bytes,
                       mesh_spacing_tolerance=mesh_spacing_tolerance)
        if not any(atoms.pbc) and has_lr:
            ev.plan['isolated_method'] = backend.term.solver.chosen_method(len(atoms))
        r = torch.as_tensor(atoms.positions, dtype=torch.float64, device=ev.home)
        if periodic:
            _, counts = backend._tile_order(r, torch.as_tensor(atoms.cell.array, dtype=r.dtype, device=r.device))
        else:
            from erstream.core.tiled import morton_order
            rp = r[morton_order(r)] if backend.sort else r
            counts = [len(t) for t in backend._tiles(rp)]
        owned = [sum(counts[rank::len(devs)]) for rank in range(len(devs))]
        mean_owned = len(atoms) / len(devs)
        planned_tiles = len(counts) if tile_shape != 'grid' else int(np.prod(grid))
        if tile_shape != 'grid':
            ev.plan['choice']['tiles'] = planned_tiles
        ev.plan.update(owned_atoms_per_rank=owned,
                       owned_atom_imbalance=dict(relative_to_mean=[n / mean_owned - 1 for n in owned],
                                                 max_over_mean=max(owned) / mean_owned,
                                                 range_over_mean=(max(owned) - min(owned)) / mean_owned),
                       tiles_per_rank=planned_tiles / len(devs), warmup_seconds=0.0)
        if planned_tiles / len(devs) < 2:
            ev.plan.setdefault('warnings', []).append(
                'Low rank balance freedom: fewer than two tiles per device; owned-atom imbalance may limit scaling.')
        # Preserve the legacy virial/NPT initialization sequence: a force-only
        # warmup before checkpoint cell restoration perturbs bitwise replay.
        # Fixed-cell force runs get the new bucket pre-tuning path.
        ev.plan.setdefault('pretuned_force_buckets',False)
        if warmup and (not compute_virial or compute_born or efield is not None or response=='retain'):
            start=time.perf_counter()
            def observing(value):
                backend.observe_tiles=value
                backend.tileset().observe_tiles=value
                # Internal calibration only: run eagerly while timing, capture graphs afterwards.
                backend.tileset()._graphs_suspended=value
                for w in range(1,getattr(backend,'W',1)):
                    backend.inqs[w].put(('observe_tiles',value))
            observing(True)
            from erstream.plan.speed import warm_buckets
            warmup_calls=warm_buckets(ev,backend,r,born=compute_born or efield is not None)
            for device in devs:
                if torch.device(device).type=='cuda':
                    torch.cuda.synchronize(device)
            observing(observe_tiles)
            ev.plan.update(warmup_seconds=time.perf_counter()-start,warmup_calls=warmup_calls,
                           pretuned_force_buckets=True)
            ev.calls=0
            ev.clear_results()
        return ev
    except BaseException:
        if hasattr(backend, 'close'):
            backend.close()
        raise


def build_evaluator(model_path, atoms, *, model_family='auto', **options):
    """Select the family before entering any model-specific hooks or CUDA work.

    Explicit MACE-only keywords are rejected by DPA even when their value equals
    a MACE default. Omitting a keyword keeps the selected family's defaults.
    """
    if model_family in ('auto', 'mace') and not Path(model_path).exists():
        if 'dpa4c' in options:
            raise ValueError('dpa4c options require a DPA checkpoint/family')
        return _build_mace_evaluator(model_path, atoms, model_family=model_family, **options)
    path, family = resolve_model(model_path, model_family, strict=False)
    if family == 'dpa4c':
        from erstream.reporting import validate_dpa_reporting
        validate_dpa_reporting(options)
        report_terms = options.pop('report_terms', False)
        options.pop('report_force_terms', False)
        from erstream.plan.backend import provider_for
        ev = provider_for(family).build(path, atoms, **options)
        ev.report_terms = report_terms
        from erstream.core.pair.method import DPA4C
        if isinstance(getattr(ev, 'plan', None), dict):
            # Architecture-driven Z*(pair) method: every DPA4C path runs the plugin's one-hop half-scatter.
            ev.plan.update(zstar_method=DPA4C[0], zstar_method_reason=DPA4C[1])
        return ev
    if 'dpa4c' in options:
        raise ValueError('dpa4c options require a DPA checkpoint/family')
    with hook_ownership('mace'):
        return _build_mace_evaluator(path, atoms, model_family=family, **options)
