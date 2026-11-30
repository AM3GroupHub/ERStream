# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Keep CPU compiler caches and test temporaries inside the working tree."""
from pathlib import Path
import os

_CACHE = Path(__file__).resolve().parents[1] / '.pytest_cache'
_CACHE.mkdir(exist_ok=True)
os.environ.setdefault('ERS_CACHE_DIR', str(_CACHE / 'erstream'))
os.environ['MPLCONFIGDIR'] = str(_CACHE / 'matplotlib')

import pytest
import warp as wp


@pytest.fixture(scope='session', autouse=True)
def local_warp_cache():
    cache = Path(__file__).resolve().parents[1] / '.pytest_cache' / 'warp'
    cache.mkdir(parents=True, exist_ok=True)
    old = wp.config.kernel_cache_dir
    wp.config.kernel_cache_dir = str(cache)
    yield
    wp.config.kernel_cache_dir = old


def pytest_configure(config):
    if config.option.basetemp is None:
        config.option.basetemp = str(Path(__file__).resolve().parents[1] / '.pytest_cache' / 'tmp')


def pytest_addoption(parser):
    parser.addoption("--dpa4c-native-variants", help="trusted campaign artifacts.json for single-process native load gate")
    parser.addoption('--dpa4c-reference-gate', help='trusted JSON for the opt-in DPA original-reference gate')
    parser.addoption('--dpa4c-neighbor-gate', action='store_true', help='opt-in exact neighbor/counter-memory GPU gate')
    parser.addoption('--dpa4c-tile-parity', help='trusted JSON inputs for opt-in DPA 32K/64K parity')
    parser.addoption('--model', help='trusted MACE-ER checkpoint for opt-in GPU gates')
    parser.addoption('--head', default=None, help='optional checkpoint head for trained regression gates')
    parser.addoption('--structure', help='small ASE-readable structure for opt-in GPU gates')


@pytest.fixture
def gpu_inputs(request):
    import torch
    from ase.io import read
    model = request.config.getoption('--model')
    structure = request.config.getoption('--structure')
    if not model or not structure or not torch.cuda.is_available():
        pytest.skip('requires CUDA, --model and --structure')
    return model, read(structure)


@pytest.fixture
def gpu_head(request):
    return request.config.getoption('--head')
