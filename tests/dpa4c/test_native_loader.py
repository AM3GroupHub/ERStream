# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""CPU ownership regressions: never dlopen a copied or conflicting library."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil

import pytest
import torch

from erstream.backends.dpa4c import build, native_loader as loader, resources
from erstream.backends.dpa4c.config import DPA4CConfig
from .toolchains import toolchain


@pytest.fixture
def registry(monkeypatch):
    monkeypatch.setattr(loader, '_BY_SHA256', {})
    monkeypatch.setattr(loader, '_NAMESPACES', {})
    calls = []
    monkeypatch.setattr(torch.ops, 'load_library', lambda path: calls.append(path))
    return calls


def test_copies_and_concurrent_loads_share_one_registration(tmp_path, registry):
    first = tmp_path / 'first.so'; first.write_bytes(b'fake CPU library')
    copy = tmp_path / 'copy.so'; shutil.copyfile(first, copy)
    digest = resources.sha256(first)
    def load(path):
        return loader.load_library_once(path, namespace='test_copy', expected_sha256=digest)
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(load, [first, copy] * 8))
    assert len(registry) == 1 and len(set(paths)) == 1
    copy.write_bytes(b'changed after first load')
    with pytest.raises(ValueError, match='identity mismatch'):
        load(copy)
    with pytest.raises(ValueError, match='different binary'):
        loader.load_library_once(copy, namespace='test_copy', expected_sha256=resources.sha256(copy))
    with pytest.raises(ValueError, match='different namespace'):
        loader.load_library_once(first, namespace='wrong', expected_sha256=digest)
    assert len(registry) == 1


def test_failed_load_is_never_retried(tmp_path, registry, monkeypatch):
    lib = tmp_path / 'bad.so'; lib.write_bytes(b'bad')
    def fail(path):
        registry.append(path)
        raise RuntimeError('partial registration')
    monkeypatch.setattr(torch.ops, 'load_library', fail)
    for message in ('partial registration', 'previous native load failed'):
        with pytest.raises(RuntimeError, match=message):
            loader.load_library_once(lib, namespace='bad', expected_sha256=resources.sha256(lib))
    assert len(registry) == 1


def test_all_build_namespaces_are_stable_unique_and_compile_time(tmp_path):
    tree = tmp_path / 'resources'
    resources.generate_resources(Path(__file__).resolve().parents[2], tree)
    plans = []
    for family, role, tile in [('sto','candidate',32768), ('sto','readout',32768),
                               ('water','candidate',32768), ('water','candidate',65536),
                               ('water','readout',32768)]:
        kwargs = dict(resources=tree, config=DPA4CConfig(node_tile=tile))
        plan = build.native_plan(family, role, 'b200', toolchain(), **kwargs)
        assert plan == build.native_plan(family, role, 'b200', toolchain(), **kwargs)
        ns = plan['inputs']['abi']['namespace']
        assert f'-DERSTREAM_DPA_NAMESPACE={ns}' in plan['commands'][0]
        plans.append(plan)
    assert len({p['inputs']['abi']['namespace'] for p in plans}) == 5
    tools = toolchain(); tools['torch_runtime_sha256'] = 'b' * 64
    other = build.native_plan('water','readout','b200',tools,resources=tree)
    assert other['inputs']['abi']['namespace'] != plans[-1]['inputs']['abi']['namespace']


def test_namespace_rejects_invalid_key():
    with pytest.raises(ValueError, match='build key'):
        build.registration_namespace('sto', 'readout', 32768, '../bad')


def test_readout_constructor_uses_shared_registry(tmp_path, registry, monkeypatch):
    from types import SimpleNamespace
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_state_readout as readout
    lib = tmp_path/'library.so'; lib.write_bytes(b'readout CPU fixture')
    record = dict(status='built', namespace='test_readout', source_sha256={},
                  library=str(lib), library_sha256=resources.sha256(lib))
    monkeypatch.setattr(readout, 'read_native_record', lambda path: dict(record))
    operation = object()
    monkeypatch.setattr(torch.ops, 'test_readout', SimpleNamespace(readout=operation), raising=False)
    loader.load_library_once(lib, namespace=record['namespace'], expected_sha256=record['library_sha256'])
    copied = tmp_path/'staged.so'; shutil.copyfile(lib, copied)
    record['library'] = str(copied)
    assert readout.StateReadoutProgram(tmp_path).operation is operation
    assert len(registry) == 1


@pytest.mark.parametrize('role', ['candidate', 'readout'])
def test_layouts_share_sources_and_report_the_compiled_tile_abi(tmp_path, role):
    tree = tmp_path / 'resources'
    resources.generate_resources(Path(__file__).resolve().parents[2], tree)
    plans = [build.native_plan(family, role, 'rtx5090', toolchain(), resources=tree)
             for family in ('water', 'sto')]
    assert plans[0]['inputs']['sources'] == plans[1]['inputs']['sources']
    for index, plan in enumerate(plans):
        abi = plan['inputs']['abi']
        assert abi['requires_tile_abi'] and abi['native_tile_limit'] == 32768
        contract = abi['structural_contract']
        assert contract['folded_pair_tables'] == bool(index)
        assert contract['table_layout'] == ('folded_type_pair' if index else 'shared')
        for command in plan['commands'][:-1]:
            assert f'-DERSTREAM_DPA_TABLE_LAYOUT={index}' in command
            assert '-DERSTREAM_DPA_NODE_TILE_LIMIT=32768' in command
    assert not any((tree / 'native/dpa4c' / family).exists() for family in ('water', 'sto'))


@pytest.mark.parametrize('family,role', [('sto', 'candidate'), ('sto', 'readout'), ('water', 'readout')])
def test_consolidation_preserves_64k_admission_boundary(tmp_path, family, role):
    # Rejected before reading resources or compiling/loading a library.
    with pytest.raises(ValueError, match='64K native variant'):
        build.native_plan(family, role, 'rtx5090', toolchain(), resources=tmp_path,
                          config=DPA4CConfig(node_tile=65536))
