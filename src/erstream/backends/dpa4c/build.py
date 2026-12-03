# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Content-addressed native build plans and fresh, architecture-checked receipts.

Preparation never probes CUDA or compiles native source. Execution is explicit and
is not numerical qualification. Both table layouts use compile-time namespaces and an explicit tile-limit ABI.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import importlib.metadata
import os
from pathlib import Path
import re
import shutil
import subprocess
import sysconfig

from .config import resolve_config
from .resources import NATIVE_FILES, PROFILES, native_source_path, contained, resource_root, sha256, verify_resources


def identity(value):
    import hashlib
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def registration_namespace(family, role, tile, build_key):
    """Stable C++ identifier from the logical content-addressed build key."""
    if family not in ('water', 'sto') or role not in NATIVE_FILES:
        raise ValueError('unknown native namespace group')
    if tile not in (32768, 65536) or not re.fullmatch('[0-9a-f]{64}', build_key):
        raise ValueError('invalid native namespace build key/tile')
    return f'erstream_dpa_{family}_{role}_tile{tile}_{build_key}'


def load_profile(name):
    if name not in PROFILES:
        raise ValueError('unknown hardware profile')
    return json.loads(Path(__file__).with_name('profiles').joinpath(name + '.json').read_text())


def validate_native_toolchain(profile, nvcc_version, torch_cuda):
    match = re.search(r'release (\d+)\.(\d+)', nvcc_version)
    if match is None:
        raise ValueError('cannot identify nvcc release')
    version = tuple(map(int, match.groups()))
    if version < tuple(profile['nvcc_min']):
        raise ValueError('nvcc too old for requested architecture')
    upper = profile['nvcc_max_exclusive']
    if upper is not None and version >= tuple(upper):
        raise ValueError('V100 requires a CUDA 12 compiler')
    if not torch_cuda or int(torch_cuda.split('.')[0]) != version[0]:
        raise ValueError('nvcc and Torch CUDA major versions differ')


def inspect_toolchain():
    """Read actual CPU-side tool/runtime identities; never query a GPU."""
    import torch
    cuda_home = os.environ.get('CUDA_HOME')
    nvcc = str(Path(cuda_home) / 'bin/nvcc') if cuda_home else shutil.which('nvcc')
    paths = {'nvcc': nvcc, 'cxx': shutil.which(os.environ.get('CXX', 'c++')),
             'ninja': shutil.which('ninja'), 'cmake': shutil.which('cmake'),
             'cuobjdump': str(Path(nvcc).with_name('cuobjdump')) if nvcc else None}
    tools = {}
    for name, path in paths.items():
        if path and Path(path).is_file():
            run = subprocess.run([path, '--version'], check=True, text=True, capture_output=True)
            tools[name] = {'version': run.stdout.strip(), 'binary_sha256': sha256(path)}
        else:
            tools[name] = None
    return {'torch': torch.__version__, 'torch_cuda': torch.version.cuda,
            'torch_cxx11_abi': bool(torch._C._GLIBCXX_USE_CXX11_ABI),
            'python_soabi': sysconfig.get_config_var('SOABI'),
            'torch_runtime_sha256': sha256(torch._C.__file__),
            'build_packages': {n: importlib.metadata.version(n) for n in ('setuptools', 'pip')},
            'tools': tools, 'evidence': 'observed'}


def _complete_toolchain(profile, toolchain):
    if toolchain.get('torch', '').split('+')[0] != profile['torch_version']:
        raise ValueError('unsupported Torch version')
    if not toolchain.get('python_soabi') or not isinstance(toolchain.get('torch_cxx11_abi'), bool):
        raise ValueError('missing runtime ABI identity')
    if not re.fullmatch('[0-9a-f]{64}', toolchain.get('torch_runtime_sha256', '')):
        raise ValueError('missing Torch runtime identity')
    tools = toolchain.get('tools', {})
    for name in ('nvcc', 'cxx', 'ninja', 'cuobjdump'):
        if not tools.get(name) or not re.fullmatch('[0-9a-f]{64}', tools[name].get('binary_sha256', '')):
            raise ValueError('missing tool identity: ' + name)
    validate_native_toolchain(profile, tools['nvcc']['version'], toolchain['torch_cuda'])


def native_plan(family, role, profile_name, toolchain, *, resources=None, config=None):
    config = resolve_config(config)
    if config.hardware_profile not in (None, profile_name):
        raise ValueError("resolved profile differs from requested native profile")
    if config.node_tile == 65536 and (family, role) != ("water", "candidate"):
        raise ValueError("64K native variant is supported only for Water candidate")
    if family not in ('sto', 'water') or role not in NATIVE_FILES:
        raise ValueError('unknown captured native group')
    profile = load_profile(profile_name)
    _complete_toolchain(profile, toolchain)
    root = Path(resources) if resources is not None else resource_root()
    verify_resources(root)
    entries = {name: sha256(contained(root, native_source_path(role, name))) for name in NATIVE_FILES[role]}
    contract = json.loads(contained(root, native_source_path(role, 'source.json')).read_text())
    layout = 'folded_type_pair' if family == 'sto' else 'shared'
    if config.node_tile not in contract['layout_node_tiles'][layout]:
        raise ValueError('unsupported native table layout/tile combination')
    recorded = contract.get('candidate_sha256', contract.get('source_sha256'))
    if {n: h for n, h in entries.items() if n != 'source.json'} != recorded:
        raise ValueError('native source contract mismatch')
    contract = {**contract, 'table_layout': layout,
                'folded_pair_tables': layout == 'folded_type_pair'}
    # Hash the complete logical build identity before inserting the namespace
    # and commands, avoiding a circular key dependency.
    registration_key = identity(dict(
        sources=entries, profile=profile, toolchain=toolchain,
        family=family, role=role, tile=config.node_tile,
        builder_sha256=sha256(Path(__file__)),
        config_sha256=sha256(Path(__file__).with_name('config.py')),
        resource_policy_sha256=sha256(Path(__file__).with_name('resources.py')),
        python_include_abi=sysconfig.get_config_var('SOABI')))
    namespace = registration_namespace(family, role, config.node_tile, registration_key)
    abi = {'family': family, 'role': role, 'node_tile': config.node_tile,
           'native_tile_limit': config.node_tile, 'requires_tile_abi': True,
           'namespace': namespace, 'structural_contract': contract}
    inputs = {'schema': 'erstream-dpa4c-native-key-v1', 'sources': entries,
              'profile': profile, 'abi': abi, 'toolchain': toolchain,
              'builder_sha256': sha256(Path(__file__)),
              'resource_policy_sha256': sha256(Path(__file__).with_name('resources.py')),
              'config_sha256': sha256(Path(__file__).with_name('config.py')),
              'python_include_abi': sysconfig.get_config_var('SOABI')}
    commands = []
    flags = ['-std=c++17', '-Xcompiler=-fPIC',
             '-D_GLIBCXX_USE_CXX11_ABI=' + str(int(toolchain['torch_cxx11_abi'])),
             '-DTORCH_API_INCLUDE_EXTENSION_H',
             '-I${TORCH_ROOT}/include', '-I${TORCH_ROOT}/include/torch/csrc/api/include',
             '-I${PYTHON_INCLUDE}', '-I${CUDA_ROOT}/include', '-I.']
    flags += ['-DERSTREAM_DPA_NAMESPACE=' + namespace]
    flags += ['-DERSTREAM_DPA_NODE_TILE_LIMIT=' + str(config.node_tile),
              '-DERSTREAM_DPA_TABLE_LAYOUT=' + str(int(layout == 'folded_type_pair'))]
    for name in entries:
        if name.endswith('.cu'):
            commands.append(['${NVCC}', '-ccbin', '${CXX}', *flags, *profile['cuda_cflags'],
                             '-c', name, '-o', name + '.o'])
    objects = [n + '.o' for n in entries if n.endswith('.cu')]
    commands.append(['${CXX}', '-shared', *profile['cflags'], *objects,
                     '-L${TORCH_ROOT}/lib', '-Wl,-rpath,${TORCH_ROOT}/lib',
                     '-L${CUDA_ROOT}/lib64', '-ltorch', '-ltorch_cpu', '-ltorch_cuda',
                     '-lc10', '-lc10_cuda', '-lcudart', '-o', 'library.so'])
    inputs['commands'] = commands
    return {'schema': 'erstream-dpa4c-native-build-v1', 'status': 'prepared',
            'build_key': identity(inputs), 'inputs': inputs, 'commands': commands,
            'qualification': 'No native build or numerical qualification',
            'release_blockers': []}


def cache_root():
    # Keep the shared cache policy, with this backend's content-addressed subtree.
    from erstream.runtime import configure_caches
    configure_caches('dpa4c-build')
    return Path(os.environ.get('ERS_CACHE_DIR', '~/.cache/erstream')).expanduser() / 'dpa4c'


def prepare_native(family, role, profile, toolchain, *, resources=None, cache=None, config=None):
    plan = native_plan(family, role, profile, toolchain, resources=resources, config=config)
    root = Path(resources) if resources is not None else resource_root()
    base = Path(cache) if cache is not None else cache_root()
    target = contained(base, plan['build_key'])
    # An occupied key is never overwritten or silently adopted.
    target.mkdir(parents=True, exist_ok=False)
    for name in NATIVE_FILES[role]:
        shutil.copyfile(contained(root, native_source_path(role, name)), target / name)
    (target / 'build.json').write_text(json.dumps(plan, indent=2) + '\n')
    return target


@contextmanager
def exclusive_build(directory):
    lock = contained(directory, '.build-lock')
    with lock.open('x'):
        try:
            yield
        finally:
            lock.unlink()


def _validate_plan(directory):
    directory = Path(directory)
    plan = json.loads(contained(directory, 'build.json').read_text())
    if identity(plan['inputs']) != plan['build_key'] or directory.name != plan['build_key']:
        raise ValueError('build key mismatch')
    if plan['commands'] != plan['inputs']['commands']:
        raise ValueError('build command mismatch')
    if (plan['inputs']['builder_sha256'] != sha256(Path(__file__))
            or plan['inputs']['resource_policy_sha256'] != sha256(Path(__file__).with_name('resources.py'))
            or plan['inputs']['config_sha256'] != sha256(Path(__file__).with_name('config.py'))
            or plan['inputs']['profile'] != load_profile(plan['inputs']['profile']['profile'])):
        raise ValueError('prepared builder/profile identity changed')
    for name, digest in plan['inputs']['sources'].items():
        if sha256(contained(directory, name)) != digest:
            raise ValueError('prepared source drift')
    return plan


def _execution_roots():
    import torch
    nvcc = shutil.which('nvcc')
    if os.environ.get('CUDA_HOME'):
        nvcc = str(Path(os.environ['CUDA_HOME']) / 'bin/nvcc')
    return {'NVCC': nvcc, 'CXX': shutil.which(os.environ.get('CXX', 'c++')),
            'TORCH_ROOT': str(Path(torch.__file__).resolve().parent),
            'CUDA_ROOT': str(Path(nvcc).resolve().parent.parent),
            'PYTHON_INCLUDE': sysconfig.get_path('include')}



def compiler_environment(roots, profile=None):
    environment = {'PATH': os.pathsep.join((str(Path(roots['NVCC']).parent),
                                    str(Path(roots['CXX']).parent), os.defpath)),
            'LANG': 'C', 'LC_ALL': 'C'}
    if profile is not None:
        environment.update(TORCH_CUDA_ARCH_LIST=profile['torch_cuda_arch_list'],
                           CMAKE_CUDA_ARCHITECTURES=profile['cmake_cuda_architectures'],
                           MAX_JOBS=str(profile['max_jobs']))
    return environment


def execute_native(directory):
    """Explicitly compile fresh objects; never read or load a captured binary."""
    directory = Path(directory)
    with exclusive_build(directory):
        plan = _validate_plan(directory)
        actual = inspect_toolchain()
        if actual != plan['inputs']['toolchain']:
            raise ValueError('prepared toolchain differs from actual tools')
        roots = _execution_roots()
        def expand(value):
            for key, path in roots.items():
                value = value.replace('${' + key + '}', path)
            return value
        if any(directory.glob('*.o')) or (directory / 'library.so').exists():
            raise FileExistsError('build directory contains an old native output')
        plan['status'] = 'building'
        executed = []
        actual_commands = []
        try:
            with (directory / 'build.log').open('x') as log:
                for command in plan['commands']:
                    argv = [expand(v) for v in command]
                    subprocess.run(argv, cwd=directory, check=True,
                                   stdout=log, stderr=subprocess.STDOUT,
                                   env=compiler_environment(roots, plan['inputs']['profile']))
                    executed.append(command)
                    actual_commands.append(identity(argv))
            cuobjdump = str(Path(roots['NVCC']).with_name('cuobjdump'))
            inspection = subprocess.check_output([cuobjdump, '--list-elf', str(directory / 'library.so')], text=True, env=compiler_environment(roots))
            sm = plan['inputs']['profile']['sm']
            architectures = set(re.findall(r'sm_\d+', inspection))
            if architectures != {sm}:
                raise ValueError('compiled library architecture mismatch')
            compiled_abi = {}
            if plan['inputs']['abi']['requires_tile_abi']:
                compiled_abi = inspect_native_abi(directory / 'library.so')
                if (compiled_abi['native_tile_limit'] != plan['inputs']['abi']['native_tile_limit']
                        or compiled_abi['namespace'] != plan['inputs']['abi']['namespace']):
                    raise ValueError('compiled native tile/namespace ABI mismatch')
            (directory / 'binary-inspection.txt').write_text(inspection)
            plan.update(native_abi=compiled_abi, status='built', library='library.so', library_sha256=sha256(directory / 'library.so'),
                        binary_architectures=sorted(architectures),
                        binary_inspection_sha256=sha256(directory / 'binary-inspection.txt'),
                        executed_commands=executed, actual_command_sha256=actual_commands,
                        command_path_policy='Executed commands use logical root tokens; exact expanded argv digests are retained.',
                        build_log_sha256=sha256(directory / 'build.log'),
                        qualification='Fresh compile only; no numerical qualification')
        except BaseException as error:
            plan.update(status='failed', error_type=type(error).__name__, executed_commands=executed)
            raise
        finally:
            (directory / 'build.json').write_text(json.dumps(plan, indent=2) + '\n')
    return plan


def verify_artifact(directory, *, profile, toolchain):
    directory = Path(directory)
    plan = _validate_plan(directory)
    if (plan['status'] != 'built' or plan['inputs']['profile'] != load_profile(profile)
            or plan['inputs']['toolchain'] != toolchain
            or plan.get('binary_architectures') != [load_profile(profile)['sm']]):
        raise ValueError('native artifact profile/toolchain mismatch')
    if (sha256(contained(directory, 'build.log')) != plan['build_log_sha256']
            or sha256(contained(directory, 'binary-inspection.txt')) != plan['binary_inspection_sha256']):
        raise ValueError('native build evidence changed')
    library = contained(directory, plan['library'])
    if plan['library'] != 'library.so' or sha256(library) != plan['library_sha256']:
        raise ValueError('native library identity mismatch')
    if plan['inputs']['abi']['requires_tile_abi']:
        if plan.get('native_abi') != {'native_tile_limit': plan['inputs']['abi']['native_tile_limit'],
                                     'namespace': plan['inputs']['abi']['namespace']}:
            raise ValueError('native tile ABI receipt mismatch')
    if plan.get('executed_commands') != plan['commands']:
        raise ValueError('incomplete native command receipt')
    return library


def load_native(directory, *, profile):
    """Verify actual runtime/device and the exact binary immediately before load."""
    import torch
    toolchain = inspect_toolchain()
    library = verify_artifact(directory, profile=profile, toolchain=toolchain)
    expected = load_profile(profile)['architecture']
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('native execution requires exactly one visible GPU')
    if '.'.join(map(str, torch.cuda.get_device_capability())) != expected:
        raise ValueError('native artifact does not match the actual GPU')
    expected_hash = sha256(library)
    from .native_loader import load_library_once
    load_library_once(library, namespace=_validate_plan(directory)['inputs']['abi']['namespace'],
                      expected_sha256=expected_hash)
    if sha256(library) != expected_hash:
        raise ValueError('native library changed during load')
    plan = _validate_plan(directory)
    abi = plan['inputs']['abi']
    if abi['requires_tile_abi'] and inspect_native_abi(library) != plan['native_abi']:
        raise ValueError('loaded native tile ABI mismatch')
    return {**abi['structural_contract'],
            'namespace': abi['namespace'], 'node_tile': abi['node_tile'],
            'native_tile_limit': abi['native_tile_limit'], 'requires_tile_abi': abi['requires_tile_abi'],
            'status': 'built', 'architecture': expected, 'library': str(library.resolve()),
            'library_sha256': sha256(library), 'loaded_library_sha256': sha256(library),
            'profile': profile, 'build_key': plan['build_key']}


def inspect_native_abi(library):
    """Read host ABI exports from an explicitly compiled library; no GPU probe."""
    import ctypes
    from .native_loader import load_library_once
    library = Path(library).resolve()
    plan = _validate_plan(library.parent)
    loaded = load_library_once(library, namespace=plan['inputs']['abi']['namespace'],
                               expected_sha256=sha256(library))
    handle = ctypes.CDLL(str(loaded))
    limit = handle.erstream_dpa_node_tile_limit
    limit.argtypes = []; limit.restype = ctypes.c_int64
    namespace = handle.erstream_dpa_registration_namespace
    namespace.argtypes = []; namespace.restype = ctypes.c_char_p
    return {'native_tile_limit': int(limit()), 'namespace': namespace().decode('ascii')}


def read_native_record(directory):
    """Resolve the portable fresh-build receipt into the legacy runtime view.

    Planning verifies source/artifact identity without loading code or probing a
    device. Execution separately calls load_native and reads the compiled ABI.
    """
    directory = Path(directory).resolve()
    record = json.loads(contained(directory, 'build.json').read_text())
    if record.get('schema') != 'erstream-dpa4c-native-build-v1':
        return record
    inputs = record['inputs']; abi = inputs['abi']
    library = verify_artifact(directory, profile=inputs['profile']['profile'], toolchain=inputs['toolchain'])
    return {**abi['structural_contract'], 'status': 'built',
            'namespace': abi['namespace'], 'node_tile': abi['node_tile'],
            'native_tile_limit': abi['native_tile_limit'], 'requires_tile_abi': abi['requires_tile_abi'],
            'architecture': inputs['profile']['architecture'], 'library': str(library.resolve()),
            'library_sha256': record['library_sha256'], 'build_key': record['build_key']}
