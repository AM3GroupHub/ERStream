# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Synthetic native toolchain description shared by the DPA4C-ER tests."""


def toolchain(cuda='13.0', nvcc='13.2', *, evidence='provided'):
    return {'torch': '2.11.0+cu' + cuda.replace('.', ''), 'torch_cuda': cuda,
            'torch_cxx11_abi': True, 'python_soabi': 'cpython-312-x86_64-linux-gnu',
            'torch_runtime_sha256': 'd' * 64, 'evidence': evidence,
            'build_packages': {'setuptools': '81.0.0', 'pip': '26.0'},
            'tools': {name: {'version': 'Cuda compilation tools, release ' + nvcc if name == 'nvcc' else name + ' version 1',
                             'binary_sha256': 'a' * 64}
                      for name in ('nvcc', 'cxx', 'ninja', 'cuobjdump', 'cmake')}}
