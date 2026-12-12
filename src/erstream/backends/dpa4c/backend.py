# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Lazy DPA model loading and exclusive, exception-safe inference sessions.

Session responsibilities follow the common evaluator API.
No path injection, historical binary loading, or reference retry is permitted.
"""
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, fields
from copy import deepcopy
from functools import wraps
import hashlib
import importlib
from importlib.metadata import PackageNotFoundError
import json
import math
import os
import shutil
from pathlib import Path
import tempfile
import types

import numpy as np
import torch

from erstream.backends.session import hook_ownership
from .config import DPA4CConfig
from .compat.toolkit_ops import require_installed, profile_identity
from . import build, resources

CAPABILITIES = dict(devices='single-node', multi_gpu='spatial-ranks-reference', boundary='periodic-3d', cell='fixed',
    outputs=['energy', 'force', 'stress', 'charge', 'born'], pair_bec_components=9,
    electric_field=True, runtime_total_charge="uncompressed-reference-only", hvp=False, filters=False,
    modes=['minimize', 'nve', 'nvt'], optimized_fallback=False)
CONFIG_KEYS = {field.name for field in fields(DPA4CConfig)}
#: Release-gate bounds between two DPA4C-ER executions (eV, eV/Angstrom, eV/Angstrom^3, e, e).
FIDELITY_LIMITS = {'energy': 1e-5, 'force': 1e-4, 'stress': 1e-5, 'charge': 1e-4, 'born_charge': 1e-5}
OPTION_KEYS = CONFIG_KEYS | {'execution', 'native_artifact', 'workspace', 'compress', 'charge_spin',
    'checkpoint_sha256', 'md_timestep_fs',
    'multi_gpu', 'rank_timeout_s', 'reference_tile_atoms'}
COMMON_KEYS = {'efield', 'charge_sign', 'devices', 'precision', 'compute_born', 'compute_virial', 'head', 'skin', 'eps_inf', 'warmup',
               'dpa4c', 'model_family'}
ENVIRONMENT = dict(STO_EXECUTOR_EARLY_HEADS='1', STO_EXECUTOR_TILED_CHARGE='1',
    STO_EXECUTOR_TWO_STREAM='0', STO_EXECUTOR_CHARGE_GRAPH='0', STO_EXECUTOR_REUSE_DESCRIPTOR='1',
    STO_PLAN_DROP_SHIFTS='1', STO_PLAN_INDEX32='1', STO_PLAN_LIFETIMES='1', STO_PLAN_PRIME_HEADS='1')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# Native namespaces outlive Python sessions in Torch. Never reload a different
# binary into an already registered namespace, including after evaluator close.
_LOADED_NATIVE = {}


def load_native_once(directory, *, profile):
    record=build.read_native_record(directory)
    namespace=record['namespace']
    previous=_LOADED_NATIVE.get(namespace)
    if previous is not None:
        if (previous['library_sha256'] != record['library_sha256'] or previous['profile'] != profile
                or previous.get('build_key') != record.get('build_key')):
            raise ValueError('native namespace already owns a different binary/profile; start a fresh process')
        return dict(previous)
    result=build.load_native(directory,profile=profile)
    _LOADED_NATIVE[namespace]=dict(result)
    return result


def stage_artifact(root, source):
    """Snapshot only a verified fresh build inside the guarded source workspace.

    The catalog requires contained source identities. These runtime snapshots
    are never wheel resources or historical binary imports, and are not loaded
    a second time under their copied path.
    """
    source=Path(source).resolve()
    record=build.read_native_record(source)
    receipt=json.loads(resources.contained(source,'build.json').read_text())
    if receipt.get('schema') != 'erstream-dpa4c-native-build-v1' or not record.get('build_key'):
        raise ValueError('only fresh ERStream native receipts can enter an execution workspace')
    names=set(receipt['inputs']['sources']) | {'build.json','library.so','build.log','binary-inspection.txt'}
    hashes={name:sha256(resources.contained(source,name)) for name in names}
    target=resources.contained(root,'builds/'+record['build_key'])
    if target.exists():
        if {p.name for p in target.iterdir()} != names:
            raise ValueError('staged native build has missing/unlisted files')
    else:
        target.mkdir(parents=True)
        for name in names:
            shutil.copyfile(resources.contained(source,name),resources.contained(target,name))
    for name,digest in hashes.items():
        if sha256(resources.contained(target,name)) != digest:
            raise ValueError('staged native artifact changed')
    staged=build.read_native_record(target)
    if staged['library_sha256'] != record['library_sha256']:
        raise ValueError('staged native library identity mismatch')
    return target


def spatial_requested(options):
    devices = options.get('devices', [0])
    return (options.get('dpa4c', {}).get('multi_gpu', False)
            or (type(devices) is int and devices > 1)
            or (isinstance(devices, (list, tuple)) and len(devices) > 1))


def validate_field(value, compute_virial=False):
    """Validate a uniform field before CUDA work or runtime force evaluation."""
    if value is None:
        return None
    field = np.asarray(value, dtype=np.float64)
    if field.shape != (3,) or not np.isfinite(field).all():
        raise ValueError('efield must be a finite three-vector in eV/Angstrom/e')
    if compute_virial:
        raise ValueError('virial/stress with efield is unsupported')
    return field.copy()


def validate_options(options, *, atoms=None, mode=None, require_artifact=True):
    from erstream.charge_sign import validate_charge_sign
    validate_charge_sign(options.get("charge_sign", "auto"))
    if options.get('precision') == 'fp32':
        raise ValueError('DPA4C does not support experimental fp32 network precision; use mixed or fp64')
    from erstream.reporting import validate_dpa_reporting
    validate_dpa_reporting(options)
    unknown = set(options) - (COMMON_KEYS | {'report_terms', 'report_force_terms'})
    if unknown:
        raise ValueError('DPA rejects MACE-only/unknown options: ' + ', '.join(sorted(unknown)))
    settings = options.get('dpa4c', {})
    if not isinstance(settings, dict):
        raise ValueError('dpa4c options must be a mapping')
    if set(settings) - OPTION_KEYS:
        raise ValueError('unknown nested dpa4c options: ' + ', '.join(sorted(map(str, set(settings) - OPTION_KEYS))))
    config = DPA4CConfig(**{key: value for key, value in settings.items() if key in CONFIG_KEYS})
    execution = settings.get('execution', 'optimized')
    if execution not in ('reference', 'optimized'):
        raise ValueError('DPA execution must be explicit reference or optimized')
    if require_artifact and execution == 'optimized' and not settings.get('native_artifact'):
        raise ValueError('DPA optimized execution requires native_artifact; no reference fallback')
    if require_artifact and execution == 'optimized' and config.hardware_profile is None:
        raise ValueError('DPA optimized execution requires hardware_profile')
    if options.get('precision', 'mixed') not in ('mixed', 'fp64'):
        raise ValueError('precision must be mixed or fp64')
    if (options.get('precision', 'mixed') == 'fp64' and not spatial_requested(options)
            and (execution != 'reference' or settings.get('compress', 0.01) is not False)):
        raise ValueError('DPA fp64 is an all-FP64 network: it requires execution=reference and compress=false '
                         '(optimized native kernels and compressed descriptors are FP32)')
    if mode is not None and mode not in CAPABILITIES['modes']:
        raise ValueError('DPA does not support NPT/NPH/cell relaxation or mode ' + str(mode))
    devices = options.get('devices', [0])
    if spatial_requested(options):
        from .multigpu import selected_devices
        ranks = selected_devices(devices)
        if execution != 'reference':
            raise ValueError('DPA multi-GPU requires explicit execution=reference; optimized compiler is whole-system only')
        if settings.get('native_artifact'):
            raise ValueError('DPA multi-GPU refuses single-GPU native artifacts')
        if options.get('precision', 'mixed') == 'fp64' and settings.get('compress', 0.01) is not False:
            raise ValueError('DPA multi-GPU fp64 requires compress=false; compressed descriptors use float32')
        if atoms is not None and len(atoms) < len(ranks):
            raise ValueError('DPA multi-GPU requires at least one owned atom per rank')
        if options.get('efield') is not None:
            raise ValueError('DPA multi-GPU does not support efield yet; use one GPU')
    elif devices != 'all':
        devices = [f'cuda:{i}' for i in range(devices)] if type(devices) is int else devices
        if not isinstance(devices, (list, tuple)) or len(devices) != 1 or str(devices[0]) not in ('0','cuda','cuda:0'):
            raise ValueError('DPA requires one selected/visible GPU (cuda:0); use an isolated process')
    tile_atoms = settings.get('reference_tile_atoms')
    if tile_atoms is not None:
        if type(tile_atoms) is not int or tile_atoms < 1:
            raise ValueError('DPA reference_tile_atoms must be a positive integer')
        if (execution != 'reference' or settings.get('compress', 0.01) is not False or spatial_requested(options)
                or options.get('devices', [0]) == 'all'):
            raise ValueError('DPA reference_tile_atoms requires one explicit GPU, execution=reference and compress=false')
    if type(settings.get('multi_gpu', False)) is not bool:
        raise ValueError('DPA multi_gpu must be boolean')
    rank_timeout = settings.get('rank_timeout_s', 120)
    if type(rank_timeout) is not int or not 1 <= rank_timeout <= 900:
        raise ValueError('DPA rank_timeout_s must be an integer in [1, 900]')
    eps = options.get('eps_inf', 1.0)
    skin = options.get('skin', 0.5)
    compress = settings.get('compress', 0.01)
    for name, value, positive in [('eps_inf',eps,True),('skin',skin,False),('compress',compress,True)]:
        if name == 'compress' and value is False and execution == 'reference':
            continue
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or (value <= 0 if positive else value < 0):
            raise ValueError('invalid DPA ' + name)
    validate_field(options.get('efield'), options.get('compute_virial', False))
    condition = settings.get('charge_spin', [0.0 if atoms is None else atoms.info.get('total_charge', atoms.info.get('charge', 0.0)), 1.0])
    if (not isinstance(condition, (list, tuple)) or len(condition) != 2
            or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in condition)
            or condition[1] < 1 or condition[1] != int(condition[1])):
        raise ValueError('charge_spin requires finite charge and positive integer multiplicity')
    if atoms is not None:
        if not len(atoms) or not all(atoms.pbc):
            raise ValueError('DPA requires a nonempty, fully periodic structure; slab/open are unsupported')
        if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell.array).all() or np.linalg.det(atoms.cell.array) <= 0:
            raise ValueError('DPA requires finite geometry and a positive cell volume')
        actual = float(atoms.info.get('total_charge', atoms.info.get('charge', 0.0)))
        if 'total_charge' in atoms.info and 'charge' in atoms.info and atoms.info['total_charge'] != atoms.info['charge']:
            raise ValueError('charge and total_charge disagree')
        if actual != condition[0]:
            raise ValueError('total_charge and charge_spin[0] disagree')
    for name, value in ENVIRONMENT.items():
        if name in os.environ and os.environ[name] != value:
            raise ValueError('conflicting DPA environment override: ' + name)
    if 'DP_NODE_TILE' in os.environ and os.environ['DP_NODE_TILE'] != str(config.fitting_subtile):
        raise ValueError('DP_NODE_TILE conflicts with resolved DPA fitting subtile')
    if 'DPA_GRID_MAX_BINS' in os.environ:
        raise ValueError('legacy DPA_GRID_MAX_BINS overlay is unsupported; use explicit config')
    step=settings.get('md_timestep_fs',0.5)
    if isinstance(step,bool) or not isinstance(step,(int,float)) or not math.isfinite(step) or step<=0:
        raise ValueError('invalid DPA MD timestep')
    return config


# DeePMD's floating precision names (deepmd.dpmodel.common.PRECISION_DICT).
FLOAT_PRECISIONS = ('float16', 'half', 'bfloat16', 'float32', 'single', 'float64', 'double', 'default')


def fp64_model_params(params):
    """Return a copy of a checkpoint's model config with every module set to FP64.

    DeePMD modules cast their inputs to the dtype named by their own
    ``precision`` setting, so converting parameters alone (``model.double()``)
    leaves FP32 casts inside an FP64 network. Rewriting the recorded precision
    before construction builds every descriptor, fitting and charge-head layer
    as FP64; trained FP32 weights are then widened exactly by ``load_state_dict``.
    """
    def convert(value, path):
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                where = path + '/' + str(key)
                if key == 'precision':
                    if not isinstance(item, str) or item.lower() not in FLOAT_PRECISIONS:
                        raise ValueError('unknown DPA module precision at ' + where + ': ' + repr(item))
                    result[key] = 'float64'
                elif key == 'use_amp' and item:
                    raise ValueError('DPA fp64 refuses automatic mixed precision (use_amp) at ' + where)
                else:
                    result[key] = convert(item, where)
            return result
        if isinstance(value, (list, tuple)):
            return type(value)(convert(item, f'{path}[{index}]') for index, item in enumerate(value))
        return value
    return convert(deepcopy(params), '')


def fp64_loader():
    """The pinned plugin's ``load_model`` with an FP64-rewriting constructor.

    The function is rebuilt over a private copy of its module globals, so the
    plugin module is never patched: concurrent mixed and FP64 loads cannot
    observe or restore each other's constructor.
    """
    upstream = importlib.import_module('deepmd_lr.ase')
    original = upstream.load_model
    constructor = original.__globals__['get_model']
    def get_model(params):
        return constructor(fp64_model_params(params))
    namespace = dict(original.__globals__, get_model=get_model)
    loader = types.FunctionType(original.__code__, namespace, original.__name__,
                                original.__defaults__, original.__closure__)
    loader.__kwdefaults__ = None if original.__kwdefaults__ is None else dict(original.__kwdefaults__)
    return loader


def fp64_violations(model):
    """Names of floating parameters/buffers or module precisions that are not FP64."""
    bad = [name for name, tensor in list(model.named_parameters()) + list(model.named_buffers())
           if tensor.is_floating_point() and tensor.dtype != torch.float64]
    for name, module in model.named_modules():
        value = module.__dict__.get('precision')
        if isinstance(value, str) and value.lower() != 'float64':
            bad.append((name or '<model>') + '.precision=' + value)
    return bad


def plugin_identity():
    """Verify the selected installed plugin against shipped frozen source hashes."""
    module = importlib.import_module('deepmd_lr')
    root = Path(module.__file__).resolve().parent.parent
    try:
        manifest = resources.verify_resources()['files']
        expected = {name.removeprefix('backend/'): digest for name,digest in manifest.items()
                    if name.startswith('backend/deepmd_lr/') and name.endswith('.py')}
    except RuntimeError:
        files = resources.source_manifest()['plugin']['files']
        expected = {name.removeprefix('plugins/deepmd-lr/'): digest for name, digest in files.items()
                    if name.startswith('plugins/deepmd-lr/deepmd_lr/') and name.endswith('.py')}
    if not expected:
        raise ValueError('missing frozen DPA plugin identities')
    for name, digest in expected.items():
        if sha256(root/name) != digest:
            raise ValueError('installed DPA plugin differs from pinned source: ' + name)
    return root, expected


def load_model(path, *, precision='mixed', cueq=None, device='cuda:0', head=None, backend_options=None):
    if cueq is not None:
        raise ValueError('cueq is MACE-only; omit it for DPA')
    settings = dict(backend_options or {})
    validate_options(dict(precision=precision, dpa4c=settings), require_artifact=False)
    if settings.get('checkpoint_sha256') and sha256(path) != settings['checkpoint_sha256']:
        raise ValueError('DPA checkpoint SHA256 assertion failed')
    try:
        require_installed(settings.get('toolkit_ops','0.6.0'))
        _, plugin_sources = plugin_identity()
        from deepmd_lr.ase import load_model as upstream_load
    except (ModuleNotFoundError, PackageNotFoundError) as error:
        if isinstance(error,PackageNotFoundError) or (error.name or '').split('.')[0] in {'deepmd','deepmd_lr','nvalchemiops'}:
            raise RuntimeError('DPA dependencies missing; install the dpa4c extra and the plugins/deepmd-lr plugin') from error
        raise
    if precision == 'fp64':
        # Record what the checkpoint stores, then build an all-FP64 network.
        state = torch.load(str(path), map_location='cpu', weights_only=False)['model']
        upstream_dtypes = {key: str(value.dtype) for key, value in state.items() if isinstance(value, torch.Tensor)}
        del state
        model = fp64_loader()(str(path), device='cpu', head=head)
        model.double()
        violations = fp64_violations(model)
        if violations:
            raise ValueError('DPA fp64 network is not all FP64: ' + ', '.join(violations[:5]))
    else:
        model = upstream_load(str(path), device='cpu', head=head)
        upstream_dtypes={name:str(parameter.dtype) for name,parameter in model.named_parameters()}
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if not model.has_long_range:
        raise ValueError('DPA requires an enabled long-range head')
    from deepmd_lr.model.lr_model import require_one_hop
    require_one_hop(model, 'ERStream DPA4C backend')
    if (getattr(model, 'has_multipoles', False) or getattr(model, 'has_charge_envelope', False)
            or getattr(model, 'zbl', None) is not None):
        raise ValueError('ERStream DPA4C backend supports charge-only DPA4C models without ZBL or a charge envelope')
    if getattr(model, 'trained_charge_filter', None) is not None:
        raise ValueError('DPA charge filters are unsupported')
    model.to(device)
    counts = {}
    for name, parameter in model.named_parameters():
        counts[name] = str(parameter.dtype)
    return model, dict(model_family='dpa4c',checkpoint_sha256=sha256(path),head=head,
        type_map=list(model.get_type_map()),cutoff=float(model.get_rcut()),precision=precision,capabilities=deepcopy(CAPABILITIES),
        units=dict(energy='eV',force='eV/Angstrom',stress='eV/Angstrom^3',charge='e',born='e',virial='eV'),
        precision_policy=dict(policy='upstream-loader-dtypes' if precision=='mixed' else 'fp64-all-network',
            upstream_loaded_parameter_dtypes=upstream_dtypes,
            **({} if precision == 'mixed' else {'module_precision': 'float64', 'stored_dtypes_source': 'checkpoint'}),parameter_dtypes=counts,geometry_dtype='torch.float64',final_force_bec_dtype='torch.float64'),
        plugin_source_sha256=plugin_sources,toolkit_source_identity=profile_identity(settings.get('toolkit_ops','0.6.0')))


@contextmanager
def raw_charge_observer():
    """Retain the unprojected charge input without changing any calculation.

    Enter after compiler hooks, so their exact producer/source guards see the
    pinned original. Both reference and optimized global solve return the same
    extra diagnostic; snapshot ownership belongs to the common wrapper.
    """
    from deepmd_lr.nvalchemi import driver
    original = driver._long_range_global
    @wraps(original)
    def observe(*args, **kwargs):
        result = original(*args, **kwargs)
        raw = args[3] if len(args) > 3 else kwargs['raw_charge']
        result['raw_charge'] = raw.detach().reshape(-1)
        return result
    driver._long_range_global = observe
    try:
        yield
    finally:
        driver._long_range_global = original


class ObservedLowering:
    """Add a data-only observer after the guarded pipeline has activated."""
    def __init__(self, base):
        self.base = base

    def __getattr__(self, name):
        return getattr(self.base, name)

    def eligible(self, key, recipe):
        return self.base.eligible(key, recipe)

    @contextmanager
    def activate(self, recipe):
        with self.base.activate(recipe) as record:
            with raw_charge_observer():
                yield record


class DPABackend:
    def __init__(self, options):
        self.options = dict(options)
        self.settings = dict(options.get('dpa4c', {}))
        self.config = validate_options(options)
        self.execution = self.settings.get('execution', 'optimized')
        self.charge_spin = tuple(self.settings.get('charge_spin', [0.,1.]))
        self._stack, self.evaluator, self._run = ExitStack(), None, None
        self._closed = False
        self._used = False

    def open(self, path, atoms):
        if self._used or self._closed:
            raise RuntimeError('DPA backend instances cannot be reopened')
        self._used = True
        validate_options(self.options, atoms=atoms)
        if 'charge_spin' not in self.settings:
            self.charge_spin = (float(atoms.info.get('total_charge', atoms.info.get('charge', 0.0))), 1.0)
        self.plan = describe_plan(path, atoms, self.options)
        stack = self._stack
        try:
            stack.enter_context(hook_ownership('dpa4c'))
            try:
                require_installed(self.config.toolkit_ops)
            except PackageNotFoundError as error:
                raise RuntimeError('DPA dependencies missing; install the dpa4c extra and pinned plugin') from error
            old = (torch.get_float32_matmul_precision(),torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
            def restore_math():
                torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32 = old[1:]
                torch.set_float32_matmul_precision(old[0])
            stack.callback(restore_math)
            torch.set_float32_matmul_precision('highest')
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
            if spatial_requested(self.options) or self.settings.get('reference_tile_atoms') is not None:
                return self._open_spatial(path, atoms)
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError('DPA requires exactly one visible CUDA GPU in an isolated process')
            from erstream.runtime import configure_caches
            cache_keys=('TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','ERS_OWNS_TRITON_CACHE_DIR','ERS_OWNS_TORCHINDUCTOR_CACHE_DIR')
            previous_cache={key:os.environ.get(key) for key in cache_keys}
            def restore_cache_environment():
                for key,value in previous_cache.items():
                    if value is None:os.environ.pop(key,None)
                    else:os.environ[key]=value
            stack.callback(restore_cache_environment)
            configure_caches('cuda:0')
            self.model, self.metadata = load_model(path, precision=self.options.get('precision','mixed'),
                head=self.options.get('head'), device='cpu', backend_options=self.settings)
            if not set(atoms.get_chemical_symbols()) <= set(self.model.get_type_map()):
                raise ValueError('structure species are absent from the DPA checkpoint type map')
            self.model.to('cuda:0')
            from deepmd_lr.nvalchemi.setup import build_evaluator
            from deepmd_lr.nvalchemi.bec_schedule import compiled_bec_inference
            if self.execution == 'optimized':
                stack.enter_context(compiled_bec_inference(self.model))
            self.evaluator = build_evaluator(self.model, atoms, devices=['cuda:0'],
                charge_spin=self.charge_spin, compress=self.settings.get('compress',0.01),
                skin=self.options.get('skin',0.5), memory_headroom=None,
                compute_virial=True if self.execution=='optimized' else self.options.get('compute_virial',False),
                compute_born=True if self.execution=='optimized' else self.options.get('compute_born',False),
                eps_inf=self.options.get('eps_inf',1.), execution='joint' if self.execution=='optimized' else 'reference',
                assembly_precision='float64')
            def release_evaluator():
                close=getattr(self.evaluator,'close',None)
                if close is not None:close()
                else:
                    self.evaluator._partitions=None
                    self.evaluator._reference_positions=None
                    self.evaluator._replicas={}
                    self.evaluator.results={}
            stack.callback(release_evaluator)
            self.plan = describe_plan(path, atoms, self.options, metadata=self.metadata)
            if self.execution == 'optimized':
                self._activate_optimized(path, atoms)
            else:
                from .lr_inference_executor import _DISPATCH_LOCK
                if not _DISPATCH_LOCK.acquire(blocking=False):
                    raise RuntimeError('DPA dispatch is owned by another session')
                stack.callback(_DISPATCH_LOCK.release)
                stack.enter_context(raw_charge_observer())
                self._run = self.evaluator
                self.plan['execution_receipt'] = dict(path='reference', optimized=False, reference_calls=0)
            return self
        except BaseException:
            self.close()
            raise

    def _open_spatial(self, path, atoms):
        from .multigpu import SpatialRanks, selected_devices
        from erstream.runtime import configure_caches
        devices = selected_devices(self.options.get('devices', [0]))
        if not torch.cuda.is_available() or any(int(d.split(':')[1]) >= torch.cuda.device_count() for d in devices):
            raise RuntimeError('DPA multi-GPU selection is unavailable; no single-GPU fallback')
        from .lr_inference_executor import _DISPATCH_LOCK
        if not _DISPATCH_LOCK.acquire(blocking=False):
            raise RuntimeError('DPA dispatch is owned by another session')
        self._stack.callback(_DISPATCH_LOCK.release)
        previous_device = torch.cuda.current_device()
        self._stack.callback(torch.cuda.set_device, previous_device)
        torch.cuda.set_device(devices[0])
        cache_keys = ('TRITON_CACHE_DIR', 'TORCHINDUCTOR_CACHE_DIR', 'DP_CUDA_INFER',
                      'ERS_OWNS_TRITON_CACHE_DIR', 'ERS_OWNS_TORCHINDUCTOR_CACHE_DIR')
        previous_cache = {key: os.environ.get(key) for key in cache_keys}
        def restore_cache():
            for key, value in previous_cache.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        self._stack.callback(restore_cache)
        configure_caches(devices[0])
        self.model, self.metadata = load_model(path, precision=self.options.get('precision', 'mixed'),
            head=self.options.get('head'), device=devices[0], backend_options=self.settings)
        type_map = self.model.get_type_map()
        if not set(atoms.get_chemical_symbols()) <= set(type_map):
            raise ValueError('structure species are absent from the DPA checkpoint type map')
        atype = np.array([type_map.index(symbol) for symbol in atoms.get_chemical_symbols()])
        cfg = dict(path=str(Path(path).resolve()), devices=devices, atype=atype,
                   precision=self.options.get('precision', 'mixed'), head=self.options.get('head'),
                   checkpoint_sha256=self.metadata['checkpoint_sha256'], settings=self.settings,
                   charge_spin=self.charge_spin, eps_inf=self.options.get('eps_inf', 1.),
                   skin=self.options.get('skin', 0.5), rank_timeout_s=self.settings.get('rank_timeout_s', 120))
        tile_atoms = self.settings.get('reference_tile_atoms')
        if tile_atoms is not None:
            from .tiled_reference import TiledReference
            self.evaluator = TiledReference(self.model, atype, atoms.cell.array, dict(cfg, tile_atoms=tile_atoms))
        else:
            self.evaluator = SpatialRanks(self.model, atype, atoms.cell.array, cfg)
        self._stack.callback(self.evaluator.close)
        self._run = self.evaluator
        self.plan = describe_plan(path, atoms, self.options, metadata=self.metadata)
        if tile_atoms is not None:
            self.plan['execution_receipt'] = dict(path='tiled-reference', optimized=False, reference_calls=0,
                tile_atoms=tile_atoms, passes=2, pme='global', devices=devices,
                rank_execution='deepmd-uncompressed', qualification='GPU pending')
            return self
        self.plan['execution_receipt'] = dict(path='spatial-ranks-reference', optimized=False,
            reference_calls=0, ranks=len(devices), devices=devices, comm='queue', pme='root',
            rank_execution='deepmd-compressed' if self.settings.get('compress', 0.01) else 'deepmd-uncompressed',
            qualification='GPU pending', rank_receipts=deepcopy(self.evaluator.rank_receipts))
        return self

    def _activate_optimized(self, path, atoms):
        from .lr_pipeline_compiler import compile_inference_pipeline, PipelineCompileBudget
        from .lr_pipeline_capacity_catalog import PipelineEvaluatorRuntimeKey, compile_capacity_variants
        from .lr_strategy_catalog import NativeArtifact
        from .lr_graph_preflight import prepare_runtime_key
        from .lr_candidate_session import candidate_session
        from .lr_pme_force_buffer_backend import compile_pme_force_buffers
        from .lr_identity_strain_backend import compile_identity_strain
        from .lr_pme_unit_gradient_backend import compile_unit_pme_gradients
        from .lr_charge_mask_cache_backend import compile_charge_mask_cache
        from .lr_single_system_pme_backend import compile_single_system_pme
        from .lr_byte_image_packets_backend import compile_byte_image_packets
        from .lr_pme_force_flow_backend import compile_pme_force_flow
        from .lr_fft_shared_workspace_backend import compile_shared_fft_workspace
        previous={key:os.environ.get(key) for key in ENVIRONMENT}
        def restore_environment():
            for key,value in previous.items():
                if value is None:os.environ.pop(key,None)
                else:os.environ[key]=value
        self._stack.callback(restore_environment)
        os.environ.update(ENVIRONMENT)
        candidate, readout = artifact_paths(self.settings)
        profile = self.config.hardware_profile
        if profile is None:
            raise ValueError('DPA optimized execution requires hardware_profile')
        loaded=dict(candidate=load_native_once(candidate,profile=profile),
                    readout=load_native_once(readout,profile=profile))
        self.plan['native_loading']=loaded
        workspace = self.settings.get('workspace')
        if workspace is None:
            workspace = Path(os.environ.get('ERS_CACHE_DIR','~/.cache/erstream')).expanduser()/'dpa4c'/'workspaces'/self.plan['cache_key']
        workspace = Path(workspace)
        workspace.parent.mkdir(parents=True,exist_ok=True)
        try:
            root = resources.prepare_workspace(workspace)
        except RuntimeError:
            # Canonical checkout delivery; installed wheels already carry data.
            source = Path(__file__).resolve().parents[4]
            data = Path(tempfile.mkdtemp(prefix='dpa-resources-',dir=workspace.parent))
            data.rmdir()
            resources.generate_resources(source,data)
            root = resources.prepare_workspace(workspace,source=data)
        candidate=stage_artifact(root,candidate)
        readout=stage_artifact(root,readout)
        output = root/'sessions';output.mkdir(exist_ok=True)
        run = Path(tempfile.mkdtemp(prefix='run-',dir=output))
        package_root, entries = plugin_identity()
        manifest = run/'backend-source-manifest.json'
        manifest.write_text(json.dumps({'optimized_python_sha256':entries},indent=2)+'\n')
        provider = PipelineEvaluatorRuntimeKey(self.evaluator,checkpoint=Path(path),candidate=candidate,
            initial_positions=atoms.positions,package_manifest=manifest,package_root=package_root,
            environment_keys=ENVIRONMENT,md_timestep_fs=self.settings.get('md_timestep_fs',0.5),strategy_family=True,head=self.options.get('head'))
        provider.runtime_static['erstream'] = dict(family='dpa4c',config=asdict(self.config),
            precision=self.metadata['precision_policy'],head=self.options.get('head'),
            toolkit_source_identity=self.metadata['toolkit_source_identity'])
        program = compile_inference_pipeline(self.evaluator,[NativeArtifact(candidate,readout)],
            architecture=provider.architecture,source_root=root,environment=ENVIRONMENT,output=run/'lowering',
            budget=PipelineCompileBudget(memory_policies=('implicit-prefix',),max_native_artifacts=1,max_candidates=1),config=self.config)
        program = compile_capacity_variants(program,max_candidates=1,include_flat=False)
        program = compile_pme_force_buffers(program,max_candidates=1,include_unborrowed=False)
        for compiler in (compile_identity_strain,compile_unit_pme_gradients,compile_charge_mask_cache,
                         compile_single_system_pme,compile_byte_image_packets,compile_pme_force_flow,compile_shared_fft_workspace):
            program = compiler(program,max_candidates=1,include_original=False)
        if len(program.strategies) != 1:
            raise RuntimeError('no supported native DPA pipeline; reference fallback is disabled')
        strategy = program.strategies[0]
        prepare_runtime_key(provider,strategy.lowering,atoms.positions,recipe=strategy.recipe,source_sha256=strategy.source_sha256)
        self.plan['resource_admission']=dict(path='experimental',measured_costs=False,
            reason='Explicit guarded candidate; numerical/cost qualification remains pending')
        self._run = self._stack.enter_context(candidate_session(ObservedLowering(strategy.lowering),
            provider,recipe=strategy.recipe,source_sha256=strategy.source_sha256))
        self.plan.update(compilation=program.manifest,recipe=strategy.recipe,
            execution_receipt=dict(path='optimized',reference_calls=0,qualification='pending',records=self._run.records))

    def set_total_charge(self, value):
        """Change only an uncompressed reference condition, without rebuilding."""
        if self._closed:
            raise RuntimeError('DPA backend is closed')
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('total_charge must be finite')
        value = float(value)
        if value == self.charge_spin[0]:
            return
        if self.execution != 'reference':
            raise ValueError('DPA optimized total_charge cannot change: native session runtime identity pins charge_spin; build a new evaluator')
        if getattr(self.settings, 'get', lambda *_: False)('multi_gpu', False) or type(self.evaluator).__name__ == 'SpatialRanks':
            raise ValueError('DPA multi-GPU total_charge cannot change: rank workers hold the startup charge condition; build a new evaluator')
        models = [self.evaluator.model, *getattr(self.evaluator, '_replicas', {}).values()]
        if any(getattr(model, '_compressed_charge_spin', None) is not None for model in models):
            raise ValueError('DPA total_charge cannot change: charge_spin is folded into compressed tables; use reference execution with compress: false')
        from deepmd_lr.fitting.charge import resolve_charge_spin
        condition = (value, self.charge_spin[1])
        for model in models:
            resolve_charge_spin(model, condition, 1, torch.empty((), dtype=torch.float64, device=self.evaluator.home))
        self.charge_spin = self.evaluator.charge_spin = condition
        local = getattr(self.evaluator, 'local', None)
        if local is not None:
            # Sequential tiles run their forwards in this process: keep them on
            # the same condition as the global solve.
            local.charge_spin = condition
        self.settings['charge_spin'] = list(condition)
        self.plan['runtime_total_charge'] = value
        self.plan['execution_receipt']['runtime_charge_spin'] = list(condition)

    def __call__(self, positions):
        if self._closed:
            raise RuntimeError('DPA backend is closed')
        result = self._run(positions)
        if self.execution == 'reference':
            self.plan['execution_receipt']['reference_calls'] += 1
        return result

    def close(self):
        if not self._closed:
            self._closed = True
            self._stack.close()


def artifact_paths(settings):
    value = settings.get('native_artifact')
    if isinstance(value, dict):
        if set(value) != {'candidate','readout'}:
            raise ValueError('native_artifact mapping requires candidate and readout paths')
        return Path(value['candidate']).resolve(),Path(value['readout']).resolve()
    if isinstance(value,(str,Path)):
        root=Path(value).resolve()
        return root/'candidate',root/'readout'
    raise ValueError('native_artifact requires a path or candidate/readout mapping')


def describe_plan(path, atoms, options, *, metadata=None):
    from .cell_grid import plan_grid
    config = validate_options(options,atoms=atoms)
    settings = options.get('dpa4c',{})
    grid = None
    if metadata is not None and metadata.get('cutoff'):
        grid=plan_grid(atoms.cell.array,metadata['cutoff'],config=config,nodes=len(atoms))
    artifacts = {}
    if settings.get('execution','optimized')=='optimized':
        candidate,readout=artifact_paths(settings)
        for name, location in [('candidate',candidate),('readout',readout)]:
            record=build.read_native_record(location)
            if not record.get('build_key') or record.get('status') != 'built':
                raise ValueError('DPA CLI accepts only fresh ERStream native build receipts')
            if config.hardware_profile and record.get('architecture')!=build.load_profile(config.hardware_profile)['architecture']:
                raise ValueError('DPA artifact/profile architecture mismatch')
            abi_record={key:value for key,value in record.items() if key not in ('library','library_sha256','status')}
            abi_identity=hashlib.sha256(json.dumps(abi_record,sort_keys=True).encode()).hexdigest()
            if name=='candidate':
                config.validate_native(record)
                from .lr_strategy_family import dpa4c_bec_family_sha256
                abi_identity=dpa4c_bec_family_sha256(record)
            artifacts[name]=dict(library_sha256=record['library_sha256'],build_sha256=sha256(location/'build.json'),
                native_abi_sha256=abi_identity,architecture=record.get('architecture'))
    recipe=dict(efield=None if options.get('efield') is None else validate_field(options['efield']).tolist(), field_energy='unchanged (force response only)', charge_sign=options.get('charge_sign', 'auto'), execution=settings.get('execution','optimized'),config=asdict(config),artifacts=artifacts,
        md_timestep_fs=settings.get('md_timestep_fs',0.5),
        multi_gpu=spatial_requested(options),devices=options.get('devices',[0]),
        compress=settings.get('compress',0.01),
        spatial_outputs=dict(born=options.get('compute_born',False),virial=options.get('compute_virial',False)),
        rank_timeout_s=settings.get('rank_timeout_s',120),reference_tile_atoms=settings.get('reference_tile_atoms'),
        charge_spin=settings.get('charge_spin',[float(atoms.info.get('total_charge', atoms.info.get('charge', 0.0))),1.]),eps_inf=options.get('eps_inf',1.),skin=options.get('skin',0.5))
    package=Path(__file__).parent
    code={p.relative_to(package).as_posix():sha256(p) for p in package.rglob('*.py')
          if '_resources' not in p.relative_to(package).parts}
    shared=package.parents[1]
    for name in ('charge_sign.py','plan/backend.py','backends/session.py','models/loader.py','evaluator.py','ase.py','cli.py','multigpu/protocol.py'):
        code['erstream/'+name]=sha256(shared/name)
    identity=dict(backend_source_sha256=hashlib.sha256(json.dumps(code,sort_keys=True).encode()).hexdigest(),
        model_metadata_sha256=hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()).hexdigest(),family='dpa4c',checkpoint_sha256=sha256(path),head=options.get('head'),
        geometry_sha256=hashlib.sha256(np.asarray(atoms.positions,dtype='<f8').tobytes()+np.asarray(atoms.cell.array,dtype='<f8').tobytes()+np.asarray(atoms.numbers,dtype='<i8').tobytes()).hexdigest(),
        recipe=recipe,precision=options.get('precision','mixed'),toolkit_source_identity=profile_identity(config.toolkit_ops))
    from erstream.charge_sign import validate_charge_sign
    sign = validate_charge_sign(options.get('charge_sign', 'auto'))
    spatial = spatial_requested(options)
    from .multigpu import selected_devices
    rank_devices = selected_devices(options.get('devices', [0])) if spatial else ['cuda:0']
    return dict(charge_sign_setting=sign, charge_sign=None if sign == 'auto' else sign,
        schema='erstream.backend-plan.v1',model_family='dpa4c',capabilities=deepcopy(CAPABILITIES),
        execution=recipe['execution'],recipe=recipe,model_metadata=metadata,identity=identity,
        cache_key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest(),
        choice=dict(devices=len(rank_devices), rank_devices=rank_devices,
                    decomposition='spatial-one-hop' if spatial else 'whole-system',
                    comm='queue' if spatial else None, pme='root' if spatial else 'single-device'),candidates=[dict(name='guarded-dpa-native' if artifacts else 'explicit-reference',recipe=recipe)],
        memory=dict(peak_concurrent_bytes=None,known_output_bytes=len(atoms)*(3+1+1+9)*8+72,
            cell_grid=grid,unmeasured=['CSR/images','fitting/native scratch','FFT workspace','graph storage'],
            per_rank=('model + owned/halo graph + replicated O(N) FP64 geometry/response buffers; '
                      'rank 0 additionally owns PME and assembled outputs' if spatial else None),
            scope='Known buffer floor only; no measured peak or capacity admission'),
        constraints=(['explicit distinct CUDA ranks','reference execution','root PME','no single-GPU admission reuse']
                     if spatial else ['one visible GPU','supported native ABI']) +
                    ['fully periodic','fixed cell','no automatic fallback'],
        qualification='pending; no new GPU numerical or cost receipt')


def create_evaluator(path, atoms, **options):
    from .evaluator import DPA4CEvaluator
    backend=DPABackend(options)
    try:
        backend.open(path,atoms)
        return DPA4CEvaluator(backend,atoms,compute_born=options.get('compute_born',False),
            compute_virial=options.get('compute_virial',False),head=options.get('head'),efield=options.get('efield'))
    except BaseException:
        backend.close()
        raise
