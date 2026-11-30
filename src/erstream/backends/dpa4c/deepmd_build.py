# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Offline DeepMD 3.2.0 wheel preparation; never install into the active runtime."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import zipfile

from .build import identity, inspect_toolchain, load_profile, _complete_toolchain
from .resources import contained, sha256

VERSION = '3.2.0'
SOURCE_SHA256 = '37a86e487c9d4fd3dff497cbbb3cdecc346b01a3381dc65545ffe5182aa5e030'


def verified_source(archive, destination):
    archive, destination = Path(archive), Path(destination)
    if sha256(archive) != SOURCE_SHA256:
        raise ValueError('DeepMD source archive SHA256 mismatch')
    if destination.exists():
        raise FileExistsError('use a fresh extraction destination')
    with tarfile.open(archive, 'r:gz') as stream:
        members = stream.getmembers()
        if sum(m.size for m in members) > 1024 ** 3:
            raise ValueError('oversized DeepMD source archive')
        for member in members:
            contained(destination, member.name.rstrip('/'))
            if not (member.isfile() or member.isdir()):
                raise ValueError('source archive links/special files are forbidden')
            if not member.name.startswith('deepmd-kit-' + VERSION + '/'):
                if member.name.rstrip('/') != 'deepmd-kit-' + VERSION:
                    raise ValueError('unexpected archive root')
        destination.mkdir(parents=True)
        stream.extractall(destination, filter='data')
    source = destination / ('deepmd-kit-' + VERSION)
    if not (source / 'pyproject.toml').is_file():
        raise ValueError('missing DeepMD build definition')
    return source


def build_environment(profile):
    cmake = profile['cmake_cuda_architectures']
    flags = ' '.join(['-gencode', f'arch=compute_{cmake},code=sm_{cmake}'])
    return {**{k: v for k, v in profile['deepmd'].items() if k.startswith('DP_')},
            'TORCH_CUDA_ARCH_LIST': profile['architecture'],
            'CMAKE_CUDA_ARCHITECTURES': cmake, 'CUDAARCHS': cmake,
            'CMAKE_BUILD_PARALLEL_LEVEL': str(profile['deepmd_max_jobs']),
            'SETUPTOOLS_SCM_PRETEND_VERSION': VERSION,
            'CUDA_HOME': '${CUDA_ROOT}', 'CUDA_PATH': '${CUDA_ROOT}',
            'CUDAToolkit_ROOT': '${CUDA_ROOT}', 'CUDACXX': '${NVCC}', 'CXX': '${CXX}',
            'CUDAHOSTCXX': '${CXX}',
            'PYTORCH_ROOT': '${TORCH_ROOT}', 'CMAKE_PREFIX_PATH': '${TORCH_ROOT}/share/cmake',
            'CMAKE_ARGS': f'-DCMAKE_CUDA_ARCHITECTURES={cmake} -DCUDA_TOOLKIT_ROOT_DIR=${{CUDA_ROOT}} '
                          '-DCUDA_NVCC_EXECUTABLE=${NVCC} -DCMAKE_CXX_COMPILER=${CXX} -DDEEPMD_CUDA_PORTABLE_PTX=OFF '
                          '-DCMAKE_DISABLE_FIND_PACKAGE_MPI=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON '
                          '-DFETCHCONTENT_FULLY_DISCONNECTED=ON -DFETCHCONTENT_UPDATES_DISCONNECTED=ON',
            'SKBUILD_CMAKE_DEFINE': f'CMAKE_CUDA_ARCHITECTURES={cmake};DEEPMD_CUDA_PORTABLE_PTX=OFF;'
                                    f'CMAKE_DISABLE_FIND_PACKAGE_MPI=ON;CMAKE_CUDA_FLAGS={flags}'}


def prepare_deepmd(archive, destination, profile_name, toolchain):
    profile = load_profile(profile_name)
    if toolchain.get('torch', '').split('+')[0] != profile['torch_version']:
        raise ValueError('unsupported Torch version')
    _complete_toolchain(profile, toolchain)
    if not toolchain['tools'].get('cmake') or not toolchain.get('build_packages'):
        raise ValueError('missing DeepMD build-tool identities')
    if sha256(archive) != SOURCE_SHA256:
        raise ValueError('DeepMD source archive SHA256 mismatch')
    with tarfile.open(archive, 'r:gz') as stream:
        files = {m.name: identity_bytes(stream.extractfile(m).read()) for m in stream.getmembers() if m.isfile()}
    command = ['${PYTHON}', '-m', 'pip', 'wheel', '--no-index', '--no-deps',
               '--no-build-isolation', '--verbose', '--wheel-dir', 'wheels', 'source/deepmd-kit-' + VERSION]
    inputs = {'source_sha256': SOURCE_SHA256, 'profile': profile, 'toolchain': toolchain,
              'builder_sha256': sha256(Path(__file__)), 'command': command,
              'native_builder_sha256': sha256(Path(__file__).with_name('build.py')),
              'resource_policy_sha256': sha256(Path(__file__).with_name('resources.py')),
              'environment': build_environment(profile), 'source_files': files}
    key = identity(inputs)
    destination = contained(destination, key)
    destination.mkdir(parents=True, exist_ok=False)
    verified_source(archive, destination / 'source')
    if source_hashes(destination / 'source') != files:
        raise ValueError('extracted source identity mismatch')
    record = {'schema': 'erstream-dpa4c-deepmd-build-v1', 'status': 'prepared',
              'build_key': key, 'inputs': inputs,
              'scope': 'Offline wheel artifact construction only; dependency resolution and installation are separate. '
                       'No operator registration, GPU execution or numerical qualification.'}
    (destination / 'build.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


def execute_deepmd(destination):
    from .build import _execution_roots, compiler_environment, exclusive_build
    destination = Path(destination)
    with exclusive_build(destination):
        record = json.loads(contained(destination, 'build.json').read_text())
        if (identity(record['inputs']) != record['build_key'] or record['status'] != 'prepared'
                or destination.name != record['build_key']):
            raise ValueError('DeepMD plan identity/status mismatch')
        if record['inputs']['toolchain'] != inspect_toolchain():
            raise ValueError('DeepMD toolchain changed')
        if (record['inputs']['builder_sha256'] != sha256(Path(__file__))
                or record['inputs']['native_builder_sha256'] != sha256(Path(__file__).with_name('build.py'))
                or record['inputs']['resource_policy_sha256'] != sha256(Path(__file__).with_name('resources.py'))
                or record['inputs']['profile'] != load_profile(record['inputs']['profile']['profile'])):
            raise ValueError('prepared DeepMD builder/profile identity changed')
        # Re-extraction is not performed during execution. Pin the prepared tree.
        current = source_hashes(destination / 'source')
        if current != record['inputs']['source_files']:
            raise ValueError('prepared DeepMD sources changed')
        roots = {**_execution_roots(), 'PYTHON': sys.executable}
        def expand(value):
            for key, path in roots.items():
                value = value.replace('${' + key + '}', path)
            return value
        environment = compiler_environment(roots)
        environment['PATH'] = str(Path(sys.executable).parent) + os.pathsep + environment['PATH']
        environment.update({k: expand(v) for k, v in record['inputs']['environment'].items()})
        environment.update(PIP_NO_INDEX='1', PIP_DISABLE_PIP_VERSION_CHECK='1',
                           PIP_NO_CACHE_DIR='1', PIP_CONFIG_FILE=os.devnull, PYTHONNOUSERSITE='1')
        command = [expand(v) for v in record['inputs']['command']]
        if (destination / 'wheels').exists():
            raise FileExistsError('refusing pre-existing wheel outputs')
        try:
            record['status'] = 'building'
            with (destination / 'build.log').open('x') as log:
                subprocess.run(command, cwd=destination, env=environment, check=True,
                               stdout=log, stderr=subprocess.STDOUT)
            wheels = sorted((destination / 'wheels').glob('*.whl'))
            if len(wheels) != 1:
                raise ValueError('expected exactly one fresh DeepMD wheel')
            wheel = wheels[0]
            with zipfile.ZipFile(wheel) as archive:
                libraries = {n: identity_bytes(archive.read(n)) for n in archive.namelist() if n.endswith('.so')}
            if not libraries:
                raise ValueError('DeepMD wheel contains no compiled operators')
            inspections = {}
            emitted = set()
            cuobjdump = str(Path(roots['NVCC']).with_name('cuobjdump'))
            with zipfile.ZipFile(wheel) as archive:
                for name in libraries:
                    library = contained(destination / 'binary-inspection', name)
                    library.parent.mkdir(parents=True, exist_ok=True)
                    with library.open('xb') as stream:
                        stream.write(archive.read(name))
                    output = subprocess.check_output([cuobjdump, '--list-elf', str(library)],
                                                     text=True, env=environment)
                    architectures = set(re.findall(r'sm_\d+', output))
                    emitted.update(architectures)
                    inspections[name] = {'architectures': sorted(architectures),
                                         'output_sha256': identity_bytes(output.encode()),
                                         'command': ['${CUOBJDUMP}', '--list-elf',
                                                     library.relative_to(destination).as_posix()]}
            if emitted != {record['inputs']['profile']['sm']}:
                raise ValueError('DeepMD wheel architecture mismatch')
            record.update(status='built', wheel=wheel.relative_to(destination).as_posix(),
                          wheel_sha256=sha256(wheel), libraries=libraries,
                          binary_architectures=sorted(emitted), library_inspections=inspections,
                          actual_command_sha256=identity(command),
                          executed_command=record['inputs']['command'], build_log_sha256=sha256(destination / 'build.log'))
        except BaseException as error:
            record.update(status='failed', error_type=type(error).__name__)
            raise
        finally:
            (destination / 'build.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


def identity_bytes(data):
    import hashlib
    return hashlib.sha256(data).hexdigest()


def source_hashes(root):
    result = {}
    for path in sorted(root.rglob('*')):
        name = path.relative_to(root).as_posix()
        file = contained(root, name)
        if file.is_file():
            result[name] = sha256(file)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--workdir', '--cache', type=Path, help='Cache root; defaults to ERS_CACHE_DIR/dpa4c')
    parser.add_argument('--profile', choices=('v100', 'h100', 'rtx5090', 'b200'), required=True)
    parser.add_argument('--toolchain-json', type=Path)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args(argv)
    if args.execute and (args.toolchain_json or args.prepare_only):
        parser.error('execution requires observed tools')
    tools = json.loads(args.toolchain_json.read_text()) if args.toolchain_json else inspect_toolchain()
    from .build import cache_root
    cache = args.workdir if args.workdir is not None else cache_root()
    record = prepare_deepmd(args.archive, cache, args.profile, tools)
    if args.execute:
        record = execute_deepmd(cache / record['build_key'])
    print(json.dumps({'status': record['status'], 'build_key': record['build_key']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
