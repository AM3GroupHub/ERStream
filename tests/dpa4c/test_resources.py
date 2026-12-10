# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Integrity of the packaged DPA source tree, including byte-compiled installs."""
import compileall
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from erstream.backends.dpa4c import backend, resources

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def tree(tmp_path):
    path = tmp_path / 'resources'
    resources.generate_resources(ROOT, path)
    return path


def test_bytecode_caches_from_byte_compiled_install_are_ignored(tree, tmp_path):
    # pip byte-compiles every installed .py, including the packaged copies.
    assert compileall.compile_dir(str(tree), quiet=1)
    assert any(tree.rglob('__pycache__/*.pyc'))
    for folder in ('', 'backend/deepmd_lr/', 'src/erstream/backends/dpa4c/'):
        cache = tree / folder / '__pycache__'
        cache.mkdir(exist_ok=True)
        (cache / 'x.cpython-312.pyc').write_bytes(b'bytecode')
        (cache / 'x.cpython-312.opt-1.pyo').write_bytes(b'bytecode')
    manifest = resources.verify_resources(tree)
    assert resources.generate_resources(ROOT, tree, check=True) == manifest['files']
    workspace = resources.prepare_workspace(tmp_path / 'workspace', source=tree)
    assert not any(workspace.rglob('__pycache__'))


@pytest.mark.parametrize('name', [
    'backend/deepmd_lr/unlisted.py',
    'backend/deepmd_lr/unlisted.pyc',                 # sourceless bytecode is importable
    'backend/deepmd_lr/__pycache__/unlisted.py',
    'backend/deepmd_lr/__pycache__/notes.txt',
    'notices/EXTRA',
])
def test_unlisted_files_still_fail(tree, name):
    path = tree / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('x = 1\n')
    with pytest.raises(ValueError, match='missing or unlisted.*' + Path(name).name):
        resources.verify_resources(tree)


def test_missing_listed_file_still_fails_with_bytecode_present(tree):
    compileall.compile_dir(str(tree), quiet=1)
    missing = next(name for name in resources.verify_resources(tree)['files']
                   if name.startswith('backend/deepmd_lr/') and name.endswith('.py'))
    (tree / missing).unlink()
    with pytest.raises(ValueError, match='missing or unlisted.*' + Path(missing).name):
        resources.verify_resources(tree)


def test_modified_listed_file_still_fails(tree):
    name = next(n for n in resources.verify_resources(tree)['files'] if n.startswith('backend/deepmd_lr/'))
    (tree / name).write_text((tree / name).read_text() + '\n# drift\n')
    with pytest.raises(ValueError, match='hash mismatch'):
        resources.verify_resources(tree)


def test_plugin_identity_accepts_byte_compiled_resources_and_rejects_tampering(tree, monkeypatch):
    plugin = ROOT / 'plugins/deepmd-lr/deepmd_lr/__init__.py'
    monkeypatch.setitem(sys.modules, 'deepmd_lr', SimpleNamespace(__file__=str(plugin)))
    monkeypatch.setattr(resources, 'resource_root', lambda: tree)
    compileall.compile_dir(str(tree), quiet=1)
    root, expected = backend.plugin_identity()
    assert root == plugin.parent.parent and expected
    (tree / 'backend/deepmd_lr/unlisted.py').write_text('x = 1\n')
    # Integrity failures are not masked by the source-manifest fallback.
    with pytest.raises(ValueError, match='missing or unlisted'):
        backend.plugin_identity()
