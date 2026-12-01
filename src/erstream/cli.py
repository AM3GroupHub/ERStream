# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Configuration-driven ensemble workflows using mace-er integrators."""
import argparse
import io
import math
import os
import tempfile
import zipfile
import json
import copy
import signal
from pathlib import Path
import time

import numpy as np
import torch
import yaml
from ase import Atoms, units
from ase.io import read, write

from erstream import build_evaluator
from erstream.evaluator import resolve_devices
from erstream.models import ModelSpec
from erstream.backends.registry import check_family, resolve_model
from erstream.plan.resource import generate_candidates, choose

EVALUATOR_KEYS = {'report_terms', 'report_force_terms', 'charge_sign', 'dpa4c', 'model_family', 'kernels', 'execution_schedule', 'tile_shape', 'owners_per_tile', 'cuda_graphs', 'devices', 'precision', 'tiles', 'skin', 'compute_born', 'pair_schedule', 'cueq', 'head', 'response',
                  'efield', 'eps_inf', 'mesh_spacing', 'mesh_policy', 'pme_chunk_bytes', 'spline_order', 'solver_kwargs', 'warmup',
                  'compute_virial', 'mesh_spacing_tolerance', 'planner', 'probe_calls', 'min_atoms_per_gpu', 'response_per_atom_bytes', 'objective', 'memory_probe', 'memory_model', 'topology_backend', 'topology', 'bucket_policy', 'observe_tiles'}
RUN_KEYS = {'mode', 'steps', 'dt_fs', 'temperature_K', 'friction_fs', 'thermostat', 'tau_fs', 'seed',
            'log_every', 'frame_every', 'checkpoint_every', 'resume', 'fmax', 'born_every', 'max_temperature',
            'pressure_au', 'pdamp_fs', 'cell', 'tchain', 'tloop', 'smax', 'initialize_velocities', 'max_hours'}


def read_config(path):
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    if not isinstance(cfg, dict):
        raise ValueError('configuration must be a mapping')
    unknown = set(cfg) - {'model', 'input', 'pbc', 'total_charge', 'output', 'evaluator', 'run', 'diagnostics',
                           'replicas', 'inputs', 'seeds', 'stages'}
    if unknown or not {'model', 'input'} <= cfg.keys():
        raise ValueError(f'configuration requires model and input; unknown keys: {sorted(unknown)}')
    for key, allowed in [('evaluator', EVALUATOR_KEYS), ('run', RUN_KEYS)]:
        cfg.setdefault(key, {})
        if not isinstance(cfg[key], dict):
            raise ValueError(f'invalid {key} keys: {key} must be a mapping')
        if set(cfg[key]) - allowed:
            raise ValueError(f'invalid {key} keys: {sorted(map(str, set(cfg[key]) - allowed))}')
    check_family(cfg['evaluator'].get('model_family', 'auto'))
    if cfg['run'].get('mode', 'nvt') not in ('minimize', 'nve', 'nvt', 'npt', 'nph', 'relax-cell'):
        raise ValueError('mode must be minimize, nve, nvt, npt, nph or relax-cell')
    if cfg['run'].get('thermostat', 'langevin') not in ('langevin', 'nhc'):
        raise ValueError('thermostat must be langevin or nhc')
    for key in ('steps', 'born_every', 'frame_every'):
        if int(cfg['run'].get(key, 0)) < 0:
            raise ValueError(f'{key} must be nonnegative')
    for key in ('log_every', 'checkpoint_every'):
        if int(cfg['run'].get(key, 1)) < 1:
            raise ValueError(f'{key} must be positive')
    if isinstance(cfg['input'], list):
        cfg['inputs'] = cfg['input']
        cfg['input'] = cfg['inputs'][0] if cfg['inputs'] else ''
    if 'inputs' in cfg:
        cfg['inputs'] = [str((path.parent / value).resolve()) for value in cfg['inputs']]
    if isinstance(cfg.get('replicas'), list):
        cfg['replicas'] = [str((path.parent / value).resolve()) if isinstance(value, str) else value
                           for value in cfg['replicas']]
    replica_configs(cfg)  # Validate before loading a checkpoint or touching CUDA.
    names = set()
    for stage in cfg.get('stages', []):
        if not isinstance(stage, dict) or set(stage) - (RUN_KEYS | {'name'}):
            raise ValueError('invalid stage keys')
        if stage.get('mode', 'nvt') not in ('minimize', 'nve', 'nvt', 'npt', 'nph', 'relax-cell'):
            raise ValueError('invalid stage mode')
        if stage.get('thermostat', 'langevin') not in ('langevin', 'nhc') or int(stage.get('steps', 0)) < 0:
            raise ValueError('invalid stage thermostat or steps')
        name = stage.get('name', '')
        if not name or Path(name).name != name or name in ('.', '..') or name in names:
            raise ValueError('stage requires a unique simple directory name')
        names.add(name)
    for settings in [cfg['run'], *cfg.get('stages', [])]:
        if 'max_hours' in settings and (not math.isfinite(float(settings['max_hours'])) or float(settings['max_hours']) <= 0):
            raise ValueError('max_hours must be positive and finite')
    for key in ('model', 'input', 'output'):
        if key in cfg:
            cfg[key] = str((path.parent / cfg[key]).resolve())
    if cfg['evaluator'].get('objective', 'latency') not in ('latency', 'throughput', 'capacity'):
        raise ValueError('objective must be latency, throughput or capacity')
    from erstream.charge_sign import validate_charge_sign
    validate_charge_sign(cfg['evaluator'].get('charge_sign', 'auto'))
    validate_family_modes(cfg)
    if 'dpa4c' in cfg['evaluator']:
        settings=cfg['evaluator']['dpa4c']
        if settings.get('workspace'):settings['workspace']=str((path.parent/settings['workspace']).resolve())
        artifact=settings.get('native_artifact')
        if isinstance(artifact,str):settings['native_artifact']=str((path.parent/artifact).resolve())
        elif isinstance(artifact,dict):
            settings['native_artifact']={key:str((path.parent/value).resolve()) for key,value in artifact.items()}
    return cfg


def read_atoms(cfg):
    metadata = {}
    if Path(cfg['input']).suffix == '.npz':
        with np.load(cfg['input'], allow_pickle=False) as z:
            if 'pbc' not in z and 'pbc' not in cfg:
                raise ValueError('NPZ input requires explicit pbc in the file or configuration')
            atoms = Atoms(numbers=z['numbers'], positions=z['positions'], cell=z['cell'],
                          pbc=cfg.get('pbc', z['pbc'] if 'pbc' in z else False))
            atoms.info['total_charge'] = float(z['total_charge']) if 'total_charge' in z else 0.0
            metadata = {k: z[k].copy() for k in ('solute_indices', 'atom_names', 'residue_ids') if k in z}
    else:
        atoms = read(cfg['input'])
        if 'pbc' in cfg:
            atoms.pbc = cfg['pbc']
    if 'total_charge' in cfg:
        atoms.info['total_charge'] = float(cfg['total_charge'])
    return atoms, metadata


def selected_family(cfg):
    path = Path(cfg['model'])
    family = cfg['evaluator'].get('model_family','auto')
    if path.is_file():
        return resolve_model(path,family,strict=False)[1]
    return 'mace' if family == 'auto' else family


def validate_family_modes(cfg, atoms=None):
    family = selected_family(cfg)
    if family == 'dpa4c':
        from erstream.backends.dpa4c.backend import validate_options
        for settings in [cfg.get('run',{}), *cfg.get('stages',[])]:
            validate_options(cfg['evaluator'], atoms=atoms,
                mode=settings.get('mode',cfg.get('run',{}).get('mode','nvt')), require_artifact=False)
    elif 'dpa4c' in cfg['evaluator']:
        raise ValueError('dpa4c options require a DPA checkpoint/family')
    return family


def print_plan(cfg, atoms):
    from erstream.plan.backend import provider_for
    family = validate_family_modes(cfg,atoms)
    return provider_for(family).plan(cfg,atoms)


def _print_mace_plan(cfg, atoms):
    opts = cfg['evaluator']
    from erstream.charge_sign import validate_charge_sign
    sign = validate_charge_sign(opts.get('charge_sign', 'auto'))
    sign_metadata = dict(charge_sign_setting=sign, charge_sign=None if sign == 'auto' else sign)
    model_path, family = resolve_model(cfg['model'], opts.get('model_family', 'auto'))
    devs = resolve_devices(opts.get('devices', 'all'))
    kernels = opts.get('kernels')
    if isinstance(kernels, str) and kernels == 'none':
        kernels = {}
    from erstream.core.tile_shapes import validate as validate_tile_shape
    tile_shape = opts.get('tile_shape', 'grid')
    owners_per_tile = validate_tile_shape(tile_shape, opts.get('owners_per_tile'), opts.get('tiles', 0))
    if kernels and set(kernels) - {'compiled_epilogues', 'radial'} and not opts.get('tiles') and owners_per_tile is None:
        raise ValueError('kernels: explicit tiles required for kernels other than radial/compiled_epilogues')
    spec = ModelSpec(model_path, opts.get('precision', 'mixed'), opts.get('cueq', True), opts.get('head'),
                     kernels=kernels, family=family)
    engine, meta = spec.load(devs[0])
    sign_metadata.update({key: meta.get(key, False if key == 'kernels_defaulted' else {})
                          for key in ('kernels', 'kernels_config', 'kernels_defaulted')})
    # Same architecture-driven Z*(pair) method the evaluator will run; an impossible request fails here.
    from erstream.core.pair.method import resolve as resolve_method
    zstar_method, zstar_reason = resolve_method(engine, opts.get('pair_schedule', 'auto'))
    sign_metadata.update(zstar_method=zstar_method, zstar_method_reason=zstar_reason)
    if not engine.has_long_range and (len(devs) > 1 or opts.get('compute_born') or opts.get('efield') is not None):
        raise ValueError('short-range planning requires one device and no Born charges/electric field')
    if opts.get('tiles') or owners_per_tile is not None:
        layout = (dict(grid=opts['tiles']) if tile_shape == 'grid' else
                  dict(grid=None, owners_per_tile=owners_per_tile))
        return dict(**sign_metadata, choice=dict(**layout, tile_shape=tile_shape, devices=len(devs)), explicit=True, model_family=family,
                    long_range=engine.has_long_range, alpha_inverse_A=meta['alpha_inverse_A'],
                    no_long_range_reason=meta.get('no_long_range_reason'))
    slab = sum(atoms.pbc) == 2
    if sum(atoms.pbc) == 1:
        raise ValueError('two open axes (wire boundaries) are unsupported')
    periodic = any(atoms.pbc)
    if tile_shape != 'grid' and sum(atoms.pbc) != 3:
        raise ValueError(f"tile_shape={tile_shape!r} requires fully periodic boundaries; use tile_shape='grid'")
    if slab and not engine.has_long_range:
        raise ValueError('short-range slab execution is not supported')
    if slab:
        from erstream.core.slab import prepare_slab
        atoms = atoms.copy()
        r, h = prepare_slab(atoms.positions, atoms.cell.array, tuple(atoms.pbc),
            open_axis_length=(opts.get('solver_kwargs') or {}).get('slab_open_axis_length'),
            cutoff=engine.get_rcut() + opts.get('skin', 2.))
        atoms.positions, atoms.cell = r.numpy(), h.numpy()
    virial = opts.get('compute_virial', False) or any(
        settings.get('mode', cfg['run'].get('mode')) in ('npt', 'nph', 'relax-cell')
        for settings in [cfg['run'], *cfg.get('stages', [])])
    if virial and not all(atoms.pbc):
        raise ValueError('virial requires 3D periodic boundaries')
    pme_bytes = 0
    mesh = None
    if periodic and engine.has_long_range:
        from erstream.solvers.mesh_policy import resolve as resolve_mesh
        mesh, _ = resolve_mesh(opts.get('mesh_policy', 'auto'), atoms.cell.array,
                               mesh_spacing=opts.get('mesh_spacing'), model=getattr(engine, 'model', None),
                               periodic3d=all(atoms.pbc))
        from erstream.solvers.lean_pme import peak_bytes
        pme_bytes = peak_bytes(mesh, compute_virial=virial, chunk_bytes=opts.get('pme_chunk_bytes'))
    props = [torch.cuda.get_device_properties(d) for d in devs]
    from erstream.plan import memory as allocation_model
    from erstream.plan.resource import checkpoint_hash
    born = opts.get('compute_born', False) or opts.get('efield') is not None
    key = allocation_model.calibration_key(checkpoint_hash(model_path), precision=spec.precision,
        head=engine.head_name, gpu_name=props[0].name, born=born, cueq=spec.cueq,
        boundary='periodic' if periodic else 'open', topology_backend=opts.get('topology_backend','auto'),
        zstar_method=zstar_method, kernels=meta.get('kernels_config', {}))
    allocation = opts.get('memory_model') or allocation_model.load(key, len(atoms)) or allocation_model.fallback(spec.precision,born)
    allocation = dict(allocation, checkpoint_sha256=checkpoint_hash(model_path))
    report = generate_candidates(
        atoms.positions, atoms.cell.array if periodic else None, long_range=engine.has_long_range, available=len(devs),
        total_memory=[p.total_memory for p in props], gpu_name=props[0].name, rc=engine.get_rcut(),
        hops=engine.receptive_hops, skin=opts.get('skin', 2.), precision=spec.precision, pme_bytes=pme_bytes, slab_axis=list(atoms.pbc).index(False) if slab else None, isolated_kwargs=dict(opts.get('solver_kwargs') or {}, alpha=meta['alpha_inverse_A']) if engine.has_long_range else None, compute_virial=virial, device=devs[0],
        min_atoms_per_gpu=opts.get('min_atoms_per_gpu'), force_devices=opts.get('devices', 'all') != 'all',
        born=opts.get('compute_born', False) or opts.get('efield') is not None,
        response_per_atom_bytes=opts.get('response_per_atom_bytes'), objective=opts.get('objective', 'latency'),
        memory_model=allocation, pme_mesh=mesh, topology=opts.get('topology', 'stored'), tile_shape=tile_shape)
    report = choose(report, planner='model')
    report.update(sign_metadata)
    report['model_family'] = family
    report.update(long_range=engine.has_long_range, alpha_inverse_A=meta['alpha_inverse_A'],
                  no_long_range_reason=meta.get('no_long_range_reason'))
    return report


def replica_configs(cfg):
    """Expand count+inputs/seeds, or a list of input paths or integer seeds."""
    replicas = cfg.get('replicas', len(cfg.get('inputs', [])) or 1)
    if isinstance(replicas, list):
        if not replicas or any(isinstance(x, bool) or not isinstance(x, (int, str)) for x in replicas):
            raise ValueError('replicas list must contain input paths or integer seeds')
        entries = replicas
    elif isinstance(replicas, int) and not isinstance(replicas, bool) and replicas > 0:
        entries = [None] * replicas
    else:
        raise ValueError('replicas must be a positive count or a list of inputs/seeds')
    for key in ('inputs', 'seeds'):
        if key in cfg and (not isinstance(cfg[key], list) or len(cfg[key]) != len(entries)):
            raise ValueError(f'{key} must have one entry per replica')
    if any(isinstance(s, bool) or not isinstance(s, int) for s in cfg.get('seeds', [])):
        raise ValueError('seeds must be integers')
    result = []
    for i, entry in enumerate(entries):
        child = copy.deepcopy(cfg)
        for key in ('replicas', 'inputs', 'seeds'):
            child.pop(key, None)
        child['input'] = cfg.get('inputs', [cfg['input']] * len(entries))[i]
        child.setdefault('run', {})['seed'] = cfg.get('seeds', [cfg.get('run', {}).get('seed', 17) + j
                                                           for j in range(len(entries))])[i]
        if isinstance(entry, str):
            child['input'] = entry
        elif isinstance(entry, int):
            child['run']['seed'] = entry
        child['output'] = str(Path(cfg.get('output', 'run')) / f'replica-{i:04d}')
        result.append(child)
    return result


def start_replica_group(ctx, child, group):
    """Spawn with restricted physical visibility before child module imports/CUDA init.

    Parent group IDs address its visible list; child IDs always start at zero.
    Spawn captures the temporary environment synchronously in Process.start().
    """
    local = copy.deepcopy(child)
    local['evaluator']['devices'] = list(range(len(group)))
    local['_assigned_devices'] = list(group)
    previous = os.environ.get('CUDA_VISIBLE_DEVICES')
    visible = previous.split(',') if previous is not None else None
    indices = [int(device.split(':')[1]) for device in group]
    assigned = [visible[i] if visible is not None else str(i) for i in indices]
    process = ctx.Process(target=_replica_worker, args=(local,))
    try:
        os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(assigned)
        process.start()
    finally:
        if previous is None:
            os.environ.pop('CUDA_VISIBLE_DEVICES', None)
        else:
            os.environ['CUDA_VISIBLE_DEVICES'] = previous
    return process


def _replica_worker(cfg):
    atoms, metadata = read_atoms(cfg)
    execute = run_stages if cfg.get('stages') else run
    raise SystemExit(execute(cfg, atoms, metadata, deadline=cfg.get('_allocation_deadline')))


def run_ensemble(cfg, *, deadline=None):
    """Independent spawned groups on disjoint GPUs; additional replicas run in waves."""
    import multiprocessing as mp
    if deadline is None:
        deadline = allocation_deadline(cfg['run'])
    if deadline_expired(deadline):
        return 3
    family=validate_family_modes(cfg)
    if family=='dpa4c':
        raise ValueError('DPA replica grouping requires separate isolated processes; CLI groups are unsupported')
    children = replica_configs(cfg)
    for child in children:
        child['_allocation_deadline'] = deadline
    plans = []
    for child in children:
        if len(children) > 1:
            child['evaluator']['objective'] = 'throughput'
        atoms, _ = read_atoms(child)
        plans.append(print_plan(child, atoms))
    devs = resolve_devices(cfg['evaluator'].get('devices', 'all'))
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    out = Path(cfg.get('output', 'run'))
    out.mkdir(parents=True, exist_ok=True)
    decision = dict(phase=1, execution='independent worker groups', replicas=plans, groups=[])
    active, free = [], list(devs)
    ctx = mp.get_context('spawn')
    status = 0
    try:
        pending = list(enumerate(children))
        while pending or active:
            if deadline_expired(deadline):
                pending.clear()
                status = 3
            for index, child in list(pending):
                count = plans[index]['choice']['devices']
                if count > len(free):
                    continue
                group, free = free[:count], free[count:]
                process = start_replica_group(ctx, child, group)
                active.append((process, group))
                decision['groups'].append(dict(replica=index, devices=group))
                (out / 'ensemble-plan.json').write_text(json.dumps(decision, indent=2) + '\n')
                pending.remove((index, child))
            for process, group in list(active):
                process.join(timeout=.1)
                if process.exitcode is not None:
                    status = max(status, process.exitcode if process.exitcode in (0, 3) else 1)
                    free.extend(group)
                    active.remove((process, group))
    finally:
        for process, _ in active:
            process.terminate()
            process.join()
    return status


def trim_outputs(out, step):
    """Discard output beyond a restored checkpoint after an interrupted run."""
    log = out / 'thermo.jsonl'
    if log.exists():
        kept = []
        for line in log.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                break  # incomplete last write
            if row['step'] <= step:
                kept.append(line)
        log.write_text(''.join(line + '\n' for line in kept))
    for pattern in ('frame-*.extxyz', 'born-*.npy', 'terms-*.npz'):
        for path in out.glob(pattern):
            if int(path.stem.split('-')[-1]) > step:
                path.unlink()


STOP_MARGIN_SECONDS = 20 * 60


def allocation_deadline(settings, started=None):
    """One deadline for the entire invocation, including setup and all stages."""
    started = time.time() if started is None else started
    ends = []
    if 'max_hours' in settings:
        hours = float(settings['max_hours'])
        if not math.isfinite(hours) or hours <= 0:
            raise ValueError('max_hours must be positive and finite')
        ends.append(started + hours * 3600)
    if os.environ.get('ALLOC_END'):
        end = float(os.environ['ALLOC_END'])
        if not math.isfinite(end):
            raise ValueError('ALLOC_END must be finite epoch seconds')
        ends.append(end)
    return min(ends) - STOP_MARGIN_SECONDS if ends else None


def deadline_expired(deadline):
    return deadline is not None and time.time() >= deadline


def atomic_write(path, writer):
    """Commit on the same filesystem only after a complete, flushed write."""
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.stem + '-', suffix=path.suffix, dir=path.parent)
    os.close(fd)
    temporary = Path(temporary)
    try:
        writer(temporary)
        with temporary.open('rb') as fh:
            os.fsync(fh.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def isolated_box_state(ev):
    solver = getattr(getattr(ev.ev, 'term', None), 'solver', None)
    split = getattr(solver, 'split', None)
    if split is None or split.box is None:
        return None
    box = split.box
    state = {k: (v.detach().cpu().tolist() if isinstance(v, torch.Tensor) else v)
             for k, v in box.items() if k not in ('spectrum', 'offsets', 'local')}
    state.update(_settings={k: getattr(split, k) for k in ('alpha', 'beta', 'spacing', 'cutoff', 'margin',
                                                         'core_quantile', 'max_outside_fraction')},
                 _replans=split.replans, _replan_refused=split.replan_refused)
    return state


def atomic_checkpoints(md, ev):
    """Wrap every native save, including interval/signal saves, as one transaction.

    Native save already uses tmp+rename. The outer transaction also commits the
    isolated mesh box with the integrator/RNG state; spectra are regenerated.
    """
    native_save = md.save_checkpoint
    # Read live chain buffers explicitly in FP64; widening a rounded archive
    # after saving cannot recover the thermostat state.
    if hasattr(md, 'eta'):
        native_state = md._state
        def state_fp64():
            state = native_state()
            for key in ('eta', 'eta_dot'):
                state[key] = np.array(getattr(md, key).numpy(), dtype=np.float64, copy=True)
            return state
        md._state = state_fp64

    def save(path=None):
        target = Path(path or md.checkpoint)
        def writer(temp):
            try:
                native_save(temp)
                extras = {}
                state = isolated_box_state(ev)
                if state is not None:
                    extras['erstream_isolated_box.npy'] = state
                mesh = pme_mesh_state(ev)
                if mesh is not None:
                    extras['erstream_pme_mesh.npy'] = mesh
                for name, value in extras.items():
                    array = io.BytesIO()
                    np.save(array, np.array(json.dumps(value)), allow_pickle=False)
                    with zipfile.ZipFile(temp, 'a') as archive:
                        archive.writestr(name, array.getvalue())
            finally:
                # The native writer's private temporary can survive a failed save.
                temp.with_name('.' + temp.stem + '.tmp.npz').unlink(missing_ok=True)
        atomic_write(target, writer)
        return target
    md.save_checkpoint = save


def pme_mesh_state(ev):
    """Resolved periodic PME mesh and policy of a MACE evaluator (None for open/slab/DPA runs)."""
    plan = getattr(ev, 'plan', None) or {}
    mesh = plan.get('mesh_dimensions')
    if mesh is None:
        return None
    return dict(mesh_dimensions=[int(m) for m in mesh], mesh_policy=plan.get('mesh_policy'))


#: Spacing of every periodic MACE run before the model-mesh default (legacy restarts keep it).
LEGACY_MESH_SPACING = 60 / 144


def save_final(out, atoms, *, minimized=False):
    frame = out / ('minimized.extxyz' if minimized else 'final.extxyz')
    atomic_write(frame, lambda p: write(p, atoms, format='extxyz'))
    # extxyz rounds coordinates: stage transitions must use this binary state.
    atomic_write(out / 'final.state.npz', lambda p: np.savez(
        p, numbers=atoms.numbers, positions=atoms.positions, momenta=atoms.get_momenta(),
        cell=atoms.cell.array, pbc=atoms.pbc))
    return frame


def load_final(stage_out, marker, atoms):
    state = stage_out / marker['state']
    frame = stage_out / marker['frame']
    if not frame.is_file():
        raise ValueError(f'completed stage is missing its final frame: {frame}')
    with np.load(state, allow_pickle=False) as z:
        if not np.array_equal(z['numbers'], atoms.numbers) or not np.array_equal(z['pbc'], atoms.pbc):
            raise ValueError(f'completed stage has a different system: {state}')
        atoms.set_cell(z['cell'])
        atoms.set_positions(z['positions'])
        atoms.set_momenta(z['momenta'])


def run_stages(cfg, atoms, metadata, *, deadline=None):
    """Skip committed stages and resume the current dynamics checkpoint exactly.

    Interrupted FIRE2 always restarts from its stage input: its optimizer state
    is not checkpointable in the pinned API. A step-capped FIRE2 is completed
    even if unconverged, following the droplet protocol.
    """
    if deadline is None:
        deadline = allocation_deadline(cfg['run'])
    validate_family_modes(cfg,atoms)
    initialized = False
    resume = bool(cfg['run'].get('resume'))
    out = Path(cfg.get('output', 'run'))
    if not resume and any((out / s['name'] / 'COMPLETE').exists() for s in cfg['stages']):
        raise ValueError('completed stages exist; use resume: true or a fresh output directory')
    for stage in cfg['stages']:
        stage_out = out / stage['name']
        marker_path = stage_out / 'COMPLETE'
        settings = dict(cfg['run'], **{k: v for k, v in stage.items() if k != 'name'})
        mode = settings.get('mode', 'nvt')
        if resume and marker_path.exists():
            marker = json.loads(marker_path.read_text())
            load_final(stage_out, marker, atoms)
            initialized |= mode not in ('minimize', 'relax-cell')
            continue
        if deadline_expired(deadline):
            return 3
        settings.setdefault('initialize_velocities', not initialized)
        settings['resume'] = resume and mode not in ('minimize', 'relax-cell') and (stage_out / 'state.ckpt.npz').exists()
        part = dict(cfg, run=settings, output=str(stage_out))
        status = run(part, atoms, metadata, deadline=deadline)
        if status != 0 and not (mode in ('minimize', 'relax-cell') and status == 2):
            return status
        marker = dict(frame='minimized.extxyz' if mode in ('minimize', 'relax-cell') else 'final.extxyz',
                      state='final.state.npz', status=status, steps=settings.get('steps', 1000))
        atomic_write(marker_path, lambda p: p.write_text(json.dumps(marker, indent=2) + '\n'))
        initialized |= mode not in ('minimize', 'relax-cell')
    return 0


def run(cfg, atoms, metadata, *, deadline=None):
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
    from erstream.diagnostics import SoluteDiagnostics

    family = validate_family_modes(cfg,atoms)
    opts, settings = cfg['evaluator'], cfg['run']
    out = Path(cfg.get('output', 'run')); out.mkdir(parents=True, exist_ok=True)
    if family != 'dpa4c' and settings.get('born_every') and not opts.get('compute_born') and not opts.get('tiles') \
            and opts.get('owners_per_tile') is None:
        raise ValueError('born_every requires explicit tiles (or owners_per_tile)')
    if deadline is None:
        deadline = allocation_deadline(settings)
    if deadline_expired(deadline):
        return 3
    checkpoint = out / 'state.ckpt.npz'
    restoring = bool(settings.get('resume')) and checkpoint.exists() and settings.get('mode') not in ('minimize', 'relax-cell')
    saved_mesh = None
    if restoring:
        with np.load(checkpoint, allow_pickle=False) as z:
            if 'erstream_isolated_box' in z:
                opts = dict(opts, solver_kwargs=dict(opts.get('solver_kwargs') or {},
                            box_state=json.loads(str(z['erstream_isolated_box']))))
            if 'erstream_pme_mesh' in z:
                saved_mesh = json.loads(str(z['erstream_pme_mesh']))
        if (saved_mesh is None and family != 'dpa4c' and all(atoms.pbc)
                and opts.get('mesh_spacing') is None and opts.get('mesh_policy', 'auto') == 'auto'):
            # Checkpoint written before the PME mesh was recorded: those runs all used the fixed 60/144 A spacing.
            import warnings
            warnings.warn('restart checkpoint has no PME mesh record; resuming with the legacy 60/144 A spacing',
                          RuntimeWarning, stacklevel=2)
            opts = dict(opts, mesh_spacing=LEGACY_MESH_SPACING)
    mode = settings.get('mode', 'nvt')
    opts = dict(opts)
    if mode in ('npt', 'nph', 'relax-cell'):
        opts['compute_virial'] = True
    if family == 'dpa4c':
        settings_dpa=dict(opts.get('dpa4c',{}))
        step=settings.get('dt_fs',1.0)
        if settings_dpa.get('md_timestep_fs',step)!=step:
            raise ValueError('DPA MD timestep assertion conflicts with run.dt_fs')
        settings_dpa['md_timestep_fs']=step
        opts['dpa4c']=settings_dpa
    ev = build_evaluator(cfg['model'], atoms, **opts)
    if saved_mesh is not None:
        current = pme_mesh_state(ev)
        if current is None or current['mesh_dimensions'] != saved_mesh['mesh_dimensions']:
            ev.close()
            raise ValueError(f"restart PME mesh {None if current is None else current['mesh_dimensions']} differs from "
                             f"the checkpoint's {saved_mesh['mesh_dimensions']}; set mesh_spacing/mesh_policy as in the "
                             "original run")
    if family != 'dpa4c' and settings.get('born_every') and not ev.model.has_long_range:
        ev.close()
        raise ValueError('short-range models do not support born_every')
    if family != 'dpa4c' and not ev.model.has_long_range:
        ev.plan['diagnostics_note'] = 'Charge/Born diagnostics unavailable for short-range model; geometry diagnostics retained.'
    if '_assigned_devices' in cfg:
        ev.plan['assigned_devices'] = cfg['_assigned_devices']
        ev.plan['visible_devices'] = os.environ.get('CUDA_VISIBLE_DEVICES')
    md = None
    reference = atoms.positions.copy()
    handlers = {}
    stopped = False
    def stop(*_):
        nonlocal stopped
        stopped = True
        if md is not None:
            md.stop()
    try:
        if family == 'dpa4c':
            from deepmd_lr.nvalchemi.md import Langevin, NoseHooverChainNVT, VelocityVerlet, MTKNPT, MTKNPH
            from deepmd_lr.nvalchemi.optimize import FIRE2
        else:
            from mace_er.nvalchemi.md import Langevin, NoseHooverChainNVT, VelocityVerlet, MTKNPT, MTKNPH
            from mace_er.nvalchemi.optimize import FIRE2
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1):
            handlers[sig] = signal.signal(sig, stop)
        (out / 'plan.json').write_text(json.dumps(ev.plan, indent=2) + '\n')
        if mode in ('minimize', 'relax-cell'):
            cell_args = dict(relax_cell=settings.get('cell', 'full'), pressure_au=settings.get('pressure_au', 0.0)) if mode == 'relax-cell' else {}
            opt = FIRE2(ev, atoms, **cell_args, logfile=str(out / 'minimize.log'), loginterval=settings.get('log_every', 50),
                        check=False, maxstep=0.1)
            iterator = opt.irun(fmax=settings.get('fmax', 0.5), steps=settings.get('steps', 2000),
                                **({'smax': settings.get('smax', 0.001)} if mode == 'relax-cell' else {}))
            interrupted = stopped or deadline_expired(deadline)
            try:
                if not interrupted:
                    for _ in iterator:
                        if stopped or deadline_expired(deadline):
                            interrupted = True
                            break
            finally:
                iterator.close()
                opt.close()
            if interrupted:
                return 3
            save_final(out, atoms, minimized=True)
            return 0 if opt.converged else 2
        cls = VelocityVerlet if mode == 'nve' else (
            Langevin if settings.get('thermostat', 'langevin') == 'langevin' else NoseHooverChainNVT)
        if mode in ('npt', 'nph'):
            cls = MTKNPT if mode == 'npt' else MTKNPH
        common = dict(checkpoint=str(out / 'state.ckpt.npz'), checkpoint_interval=settings.get('checkpoint_every', 20000),
                      max_temperature=settings.get('max_temperature', 2000))
        if restoring:
            md = cls.from_checkpoint(ev, atoms, out / 'state.ckpt.npz', **common)
            # Native restore routes velocities through ASE momenta (v*m/m),
            # which can change the low bits. Restore the saved device state.
            with np.load(checkpoint, allow_pickle=False) as z:
                md.thermo.set_state(positions=z['positions'], velocities=z['velocities'])
        else:
            seed = settings.get('seed', 17)
            if settings.get('initialize_velocities', True):
                MaxwellBoltzmannDistribution(atoms, temperature_K=settings.get('temperature_K', 300),
                                            rng=np.random.RandomState(seed))
                Stationary(atoms)
            args = {}
            if cls is Langevin:
                args = dict(temperature_K=settings.get('temperature_K', 300),
                            friction=settings.get('friction_fs', 0.01) / units.fs, fixcm=True, seed=seed)
            elif cls is NoseHooverChainNVT:
                args = dict(temperature_K=settings.get('temperature_K', 300),
                            tdamp=settings.get('tau_fs', 100) * units.fs, tchain=3)
            if cls in (MTKNPT, MTKNPH):
                args = dict(temperature_K=settings.get('temperature_K', 300),
                            pressure_au=settings.get('pressure_au', 0.0),
                            pdamp=settings.get('pdamp_fs', 1000) * units.fs, cell=settings.get('cell', 'full'))
                if cls is MTKNPT:
                    args.update(tdamp=settings.get('tau_fs', 100) * units.fs,
                                tchain=settings.get('tchain', 3), tloop=settings.get('tloop', 1))
            if not settings.get('initialize_velocities', True):
                # Pinned integrator constructor otherwise removes COM momentum
                # again at each stage boundary. Thermostat state still starts fresh.
                args['_restoring'] = True
            md = cls(ev, atoms, settings.get('dt_fs', 1.0) * units.fs, **args, **common)
        atomic_checkpoints(md, ev)
        def check_deadline():
            if stopped or deadline_expired(deadline):
                md.stop()
        md.attach(check_deadline, 1, sync_atoms=False)
        diag = None
        if cfg.get('diagnostics', True) and 'solute_indices' in metadata:
            diag = SoluteDiagnostics(atoms, metadata['solute_indices'], names=metadata.get('atom_names'),
                                     residue_ids=metadata.get('residue_ids'), reference=reference)
        if restoring:
            trim_outputs(out, md.nsteps)
        last = dict(t=time.perf_counter(), step=md.nsteps)
        with (out / 'thermo.jsonl').open('a' if restoring else 'w') as log:
            def log_row():
                now, step = time.perf_counter(), md.nsteps
                th = md.thermo
                row = dict(step=step, T_K=float(th.temperature), Epot_eV=float(th.potential_energy),
                           Ekin_eV=float(th.kinetic_energy), rebuilds=ev.rebuilds,
                           s_per_step=(now - last['t']) / max(1, step - last['step']))
                if mode in ('npt', 'nph'):
                    volume = float(th.volume)
                    row.update(volume_A3=volume, density_g_cm3=float(atoms.get_masses().sum()) / volume * 1.66053906660,
                               pressure_bar=float(th.pressure) / units.bar)
                if diag:
                    row.update(diag(atoms.positions))
                log.write(json.dumps(row) + '\n'); log.flush()
                last.update(t=now, step=step)
            md.attach(log_row, settings.get('log_every', 500))
            frames = settings.get('frame_every', 0)
            if frames:
                md.attach(lambda: write(out / f'frame-{md.nsteps:09d}.extxyz', atoms), frames)
                if cfg['evaluator'].get('report_terms', False):
                    def report_out():
                        from erstream.reporting import ENERGY_KEYS, FORCE_KEYS
                        np.savez(out / f'terms-{md.nsteps:09d}.npz',
                                 **{key: np.asarray(ev.results[key]) for key in ENERGY_KEYS + FORCE_KEYS
                                    if key in ev.results})
                    md.attach(report_out, frames, sync_atoms=False)
            born_every = settings.get('born_every', 0)
            if born_every:
                def born_out():
                    if 'born' in ev.results:
                        np.save(out / f'born-{md.nsteps:09d}.npy', np.asarray(ev.results['born']))
                def arm():
                    if (md.nsteps + 1) % born_every == 0:
                        ev.next_born = True
                ev.next_born = (md.nsteps + 1) % born_every == 0
                md.attach(born_out, born_every, sync_atoms=False)
                md.attach(arm, 1, sync_atoms=False)
            try:
                check_deadline()
                md.run(max(0, settings.get('steps', 1000) - md.nsteps))
            finally:
                md.save_checkpoint()
        if stopped or md.nsteps < settings.get('steps', 1000):
            return 3
        save_final(out, atoms)
        return 0
    except BaseException as error:
        if family=='dpa4c':ev.plan.update(status='failed',failure=dict(type=type(error).__name__,message=str(error)))
        raise
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        if family == 'dpa4c':
            try:
                if md is not None:md.close()
            except BaseException as error:
                ev.plan.update(status='failed',failure=dict(type=type(error).__name__,message=str(error)))
                raise
            finally:
                try:ev.close()
                finally:
                    atomic_write(out/'plan.json', lambda path:path.write_text(json.dumps(ev.plan,indent=2)+'\n'))
        else:
            if md is not None:md.close()
            try:ev.close()
            finally:
                atomic_write(out/'plan.json', lambda path:path.write_text(json.dumps(ev.plan,indent=2)+'\n'))


def gate(cfg, atoms, devices, born=False, tolerance=1e-8):
    if validate_family_modes(cfg,atoms) == 'dpa4c':
        return gate_dpa(cfg,atoms,devices,tolerance=tolerance)
    results = []
    opts = dict(cfg['evaluator'], precision='fp64', compute_born=born)
    for count in (1, devices):
        ev = build_evaluator(cfg['model'], atoms, **dict(opts, devices=count))
        try:
            e, f = ev(torch.as_tensor(atoms.positions, device=ev.home, dtype=torch.float64))
            results.append(dict(energy=e, force=f.cpu().numpy().copy(),
                                charge=None if ev.results['charge'] is None else np.asarray(ev.results['charge']).copy(),
                                born=np.asarray(ev.results['born']).copy() if born else None))
        finally:
            ev.close()
    a, b = results
    report = dict(dE_eV_per_atom=abs(a['energy'] - b['energy']) / len(atoms),
                  max_dF_eV_A=float(np.abs(a['force'] - b['force']).max()))
    if a['charge'] is not None and b['charge'] is not None:
        report['max_dq_e'] = float(np.abs(a['charge'] - b['charge']).max())
    if born:
        report['max_dZ_e'] = float(np.abs(a['born'] - b['born']).max())
    report['status'] = 'PASS' if all(x < tolerance for x in report.values()) else 'FAIL'
    if a['charge'] is None or b['charge'] is None:
        report['diagnostics_note'] = 'Charge comparison skipped: short-range model has no charge outputs.'
    return report


def gate_dpa(cfg, atoms, devices, *, tolerance=1e-8):
    """Matched pinned-plugin reference versus optimized pipeline, never two GPUs."""
    if devices != 1:
        raise ValueError('DPA reference gate requires one visible GPU')
    if tolerance != 1e-8:
        raise ValueError('DPA gate uses the five historical per-output bounds, not a scalar tolerance')
    from erstream.backends.dpa4c.backend import FIDELITY_LIMITS
    snapshots=[];receipts=[]
    for execution in ('reference','optimized'):
        options=dict(cfg['evaluator'],compute_born=True,compute_virial=True,devices=[0])
        options['dpa4c']=dict(options.get('dpa4c',{}),execution=execution)
        ev=build_evaluator(cfg['model'],atoms,**options)
        try:
            energy,force=ev(torch.as_tensor(atoms.positions,device=ev.home,dtype=torch.float64))
            snapshots.append(dict(energy=np.asarray(energy)/len(atoms),force=force.detach().cpu().numpy().copy(),
                stress=np.asarray(ev.stress).copy(),charge=np.asarray(ev.results['charge']).copy(),
                born_charge=np.asarray(ev.results['born']).copy()))
            receipts.append(copy.deepcopy(ev.plan))
        finally:
            ev.close()
    errors={key:float(np.max(np.abs(snapshots[0][key]-snapshots[1][key]))) for key in FIDELITY_LIMITS}
    return dict(model_family='dpa4c',status='PASS' if all(np.isfinite(value) and value<=FIDELITY_LIMITS[key]
                for key,value in errors.items()) else 'FAIL',maxima=errors,limits=FIDELITY_LIMITS,
                runs=receipts,scope='Five-output implementation parity; not DFT, long-MD or cost qualification')


def main(argv=None):
    parser = argparse.ArgumentParser(prog='erstream')
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('run', 'plan', 'gate'):
        p = sub.add_parser(name)
        p.add_argument('config')
        p.add_argument('--report-terms', action='store_true', default=None)
        p.add_argument('--report-force-terms', action='store_true', default=None)
        if name == 'gate':
            p.add_argument('--devices', type=int, required=True)
            p.add_argument('--born', action='store_true')
            p.add_argument('--tolerance', type=float, default=1e-8)
    args = parser.parse_args(argv)
    cfg = read_config(args.config)
    if args.report_terms or args.report_force_terms:
        cfg['evaluator']['report_terms'] = True
    if args.report_force_terms:
        cfg['evaluator']['report_force_terms'] = True
    deadline = allocation_deadline(cfg['run']) if args.command == 'run' else None
    if args.command == 'run' and any(k in cfg for k in ('replicas', 'inputs', 'seeds')):
        return run_ensemble(cfg, deadline=deadline)
    atoms, metadata = read_atoms(cfg)
    if args.command == 'plan':
        print(json.dumps(print_plan(cfg, atoms), indent=2))
        return 0
    if args.command == 'gate':
        report = gate(cfg, atoms, args.devices, args.born, args.tolerance)
        print(json.dumps(report, indent=2))
        return 0 if report['status'] == 'PASS' else 2
    if cfg.get('stages'):
        return run_stages(cfg, atoms, metadata, deadline=deadline)
    return run(cfg, atoms, metadata, deadline=deadline)


if __name__ == '__main__':
    raise SystemExit(main())
