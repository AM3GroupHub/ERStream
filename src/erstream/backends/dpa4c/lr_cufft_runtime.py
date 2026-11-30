# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Fail-closed cuFFT selection matching the active PyTorch CUDA major."""
from pathlib import Path


def cufft_library(torch_module=None):
    if torch_module is None:
        import torch as torch_module
    version = torch_module.version.cuda
    major = version.split('.')[0] if isinstance(version, str) else None
    layouts = {'12': 'nvidia/cufft/lib/libcufft.so.11',
               '13': 'nvidia/cu13/lib/libcufft.so.12'}
    if major not in layouts:
        raise RuntimeError(f'Unsupported PyTorch CUDA version for qualified cuFFT: {version!r}')
    library = Path(torch_module.__file__).resolve().parent.parent / layouts[major]
    if not library.is_file():
        raise RuntimeError(f'Qualified CUDA {major} cuFFT runtime library missing: {library}')
    return library
