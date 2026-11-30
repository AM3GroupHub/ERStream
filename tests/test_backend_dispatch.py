# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""CPU-only family selection, including failure paths before CUDA/imports."""
import hashlib
import json
import os
import pickle
import subprocess
import sys
import zipfile

import pytest
import torch

from erstream.backends import Evaluator, resolve_model
from erstream.backends import registry
from erstream.cli import gate, print_plan, read_config, run, run_ensemble
from erstream.evaluator import build_evaluator
from erstream.models import ModelSpec, load_model


def checkpoint(tmp_path, family='mace', name='unrelated.blob', legacy=False):
    path = tmp_path / name
    if family == 'mace':
        obj = torch.nn.Module()
        obj.node_embedding = torch.nn.Linear(1, 1)
        obj.interactions = torch.nn.ModuleList()
        obj.readouts = torch.nn.ModuleList()
        obj.register_buffer('r_max', torch.tensor(4.))
    elif family == 'dpa4c':
        obj = {'model': {'_extra_state': {'model_params': {
            'type': 'dp_lr', 'descriptor': {'type': 'dpa4c'}, 'long_range': {'charge_net': {}}}}}}
    else:
        obj = {'species': ['Sr', 'Ti', 'O'], 'model_family': 'mace'}
    torch.save(obj, path, _use_new_zipfile_serialization=not legacy)
    return path


def manifest(tmp_path, path, family='mace'):
    p = tmp_path / 'manifest.arbitrary'
    p.write_text(json.dumps(dict(schema='erstream.model.v1', family=family, checkpoint=path.name,
                                checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())))
    return p


def no_cuda(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail('dispatch touched CUDA')
    monkeypatch.setattr(torch.cuda, 'device_count', fail)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', fail)
    monkeypatch.setattr(torch.cuda, '_lazy_init', fail)


def test_existing_public_api_and_spec():
    import erstream
    from erstream.evaluator import ERStreamEvaluator
    assert erstream.build_evaluator is build_evaluator
    assert ERStreamEvaluator and Evaluator
    spec = ModelSpec('x', 'fp64', False, 'head')
    assert spec.family == 'auto' and spec.backend_options == {}
    assert ModelSpec(**spec.as_dict()) == pickle.loads(pickle.dumps(spec))


@pytest.mark.parametrize('name', ['water.pt', 'sto.model', 'dpa4c.json', 'no_suffix'])
def test_mace_structural_detection(tmp_path, name):
    path = checkpoint(tmp_path, name=name)
    assert resolve_model(path) == (str(path), 'mace')
    assert resolve_model(path, 'mace') == (str(path), 'mace')


def test_manifest_hash_and_agreement(tmp_path):
    path = checkpoint(tmp_path)
    p = manifest(tmp_path, path)
    assert resolve_model(p) == (str(path), 'mace')
    with pytest.raises(ValueError, match='conflicting.*explicit evaluator.model_family'):
        resolve_model(p, 'dpa4c')
    manifest(tmp_path, path, 'dpa4c')
    with pytest.raises(ValueError, match='conflicting'):
        resolve_model(p)
    path.write_bytes(b'tampered')
    with pytest.raises(ValueError, match='SHA256 mismatch'):
        resolve_model(p)


@pytest.mark.parametrize('family', ['auto', 'mace'])
def test_unknown_checkpoint_requires_explicit_family(tmp_path, family, monkeypatch):
    path = checkpoint(tmp_path, 'unknown', 'water-dpa4c.model')
    (tmp_path / 'input.json').write_text('{"model": {"descriptor": {"type": "dpa4c"}}}')
    if family == 'auto':
        with pytest.raises(ValueError, match='explicit evaluator.model_family'):
            load_model(path, device='cpu')
    else:
        import erstream.models.loader as loader
        monkeypatch.setattr(loader, '_load_mace', lambda *a, **k: ('engine', {}))
        assert load_model(path, family=family, device='cpu') == ('engine', {'model_family': 'mace'})


def test_ambiguous_detection(tmp_path, monkeypatch):
    path = checkpoint(tmp_path)
    monkeypatch.setattr(registry, '_checkpoint_families', lambda _: {'mace', 'dpa4c'})
    with pytest.raises(ValueError, match='ambiguous.*explicit evaluator.model_family'):
        resolve_model(path)


@pytest.mark.parametrize('source', ['explicit', 'checkpoint', 'manifest'])
@pytest.mark.parametrize('entry', ['loader', 'factory', 'plan', 'run', 'ensemble', 'gate'])
def test_dpa4c_disabled_before_cuda(tmp_path, monkeypatch, source, entry):
    monkeypatch.setitem(registry.BACKENDS, 'dpa4c', None)
    path = checkpoint(tmp_path, 'dpa4c' if source != 'explicit' else 'unknown')
    family = 'dpa4c' if source == 'explicit' else 'auto'
    if source == 'manifest':
        path = manifest(tmp_path, path, 'dpa4c')
    no_cuda(monkeypatch)
    with pytest.raises(RuntimeError, match='dpa4c backend is not available in this build'):
        if entry == 'loader':
            load_model(path, family=family)
        elif entry == 'factory':
            build_evaluator(path, None, model_family=family)
        elif entry == 'plan':
            print_plan(dict(model=str(path), evaluator=dict(model_family=family, tiles=2)), None)
        else:
            cfg = dict(model=str(path), input='unused', output=str(tmp_path / 'run'), run={},
                       evaluator=dict(model_family=family))
            if entry == 'run':
                run(cfg, None, {})
            elif entry == 'ensemble':
                import erstream.cli as cli
                monkeypatch.setattr(cli, 'read_atoms', lambda _: (None, {}))
                run_ensemble(cfg)
            else:
                gate(cfg, None, devices=1)


def test_selected_loader_exception_is_not_retried(tmp_path, monkeypatch):
    import erstream.models.loader as loader
    path = checkpoint(tmp_path)
    calls = []
    error = RuntimeError('selected loader failed')
    def fail(*args, **kwargs):
        calls.append(True)
        raise error
    monkeypatch.setattr(loader, '_load_mace', fail)
    with pytest.raises(RuntimeError) as caught:
        load_model(path, device='cpu')
    assert caught.value is error and calls == [True]


@pytest.mark.parametrize('family', ['mace', 'dpa4c', 'auto'])
def test_config_family(tmp_path, family):
    p = tmp_path / 'config.yaml'
    p.write_text(f'model: m\ninput: a\nevaluator: {{model_family: {family}}}\n')
    assert read_config(p)['evaluator']['model_family'] == family


def test_config_default_and_invalid_family(tmp_path):
    p = tmp_path / 'config.yaml'
    p.write_text('model: m\ninput: a\n')
    assert read_config(p)['evaluator'].get('model_family', 'auto') == 'auto'
    p.write_text('model: m\ninput: a\nevaluator: {model_family: bad}\n')
    with pytest.raises(ValueError, match='model_family must be'):
        read_config(p)


@pytest.mark.parametrize('family', ['mace', 'dpa4c'])
def test_lazy_imports_in_fresh_process(tmp_path, family):
    path = checkpoint(tmp_path, family)
    # Block the other family even if it is installed; checkpoint inspection must
    # also avoid loading the selected plugin merely to discover its family.
    code = '''
import importlib.abc
import sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.startswith(('mace', 'deepmd', 'erstream.backends.dpa4c')):
            raise AssertionError('unexpected family import: ' + fullname)
sys.meta_path.insert(0, Guard())
from erstream.models import load_model
import erstream.models.loader as loader
loader._load_mace = lambda *a, **k: ('engine', {})
try:
    if sys.argv[2] == 'dpa4c':
        from erstream.backends.registry import BACKENDS
        BACKENDS['dpa4c'] = None
        from erstream.cli import run
        run(dict(model=sys.argv[1], output=sys.argv[1] + '-run', run={}, evaluator={}), None, {})
    else:
        result = load_model(sys.argv[1], device='cpu')
except RuntimeError as error:
    assert sys.argv[2] == 'dpa4c' and 'not available in this build' in str(error)
else:
    assert sys.argv[2] == 'mace' and result[1]['model_family'] == 'mace'
assert not any(n.startswith(('mace', 'deepmd', 'erstream.backends.dpa4c')) for n in sys.modules)
'''
    result = subprocess.run([sys.executable, '-c', code, str(path), family], env=dict(os.environ),
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


class _Executable:
    def __reduce__(self):
        return eval, ('1 / 0',)


def test_inspection_does_not_execute_checkpoint_globals(tmp_path):
    path = tmp_path / 'custom'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('data.pkl', pickle.dumps(_Executable()))
    with pytest.raises(ValueError, match='explicit evaluator.model_family'):
        resolve_model(path)


def test_multihead_dpa4c_structure(tmp_path):
    params = dict(shared_dict=dict(backbone=dict(type='dpa4c')), model_dict=dict(
        bulk=dict(type='dp_lr', descriptor='backbone', long_range=dict(charge_net={})),
        short_range=dict(type='ener')))
    path = tmp_path / 'multihead'
    torch.save({'model': {'_extra_state': {'model_params': params}}}, path)
    assert resolve_model(path) == (str(path), 'dpa4c')


@pytest.mark.parametrize('change', ['schema', 'family'])
def test_invalid_manifest(tmp_path, change):
    path = manifest(tmp_path, checkpoint(tmp_path))
    data = json.loads(path.read_text())
    data[change] = 'bad'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='manifest'):
        resolve_model(path)


def test_mace_options_are_forwarded_and_metadata_preserved(tmp_path, monkeypatch):
    import erstream.models.loader as loader
    path = checkpoint(tmp_path)
    calls = []
    def fake(path, **kwargs):
        calls.append((path, kwargs))
        return 'engine', dict(precision='fp64', head='bulk')
    monkeypatch.setattr(loader, '_load_mace', fake)
    spec = ModelSpec(str(path), 'fp64', False, 'bulk')
    engine, meta = spec.load('cpu')
    assert engine == 'engine' and meta == dict(precision='fp64', head='bulk', model_family='mace')
    assert calls == [(str(path), dict(precision='fp64', cueq=False, device='cpu', head='bulk'))]


@pytest.mark.parametrize('family', ['mace', 'dpa4c'])
def test_legacy_torch_serialization(tmp_path, family):
    path = checkpoint(tmp_path, family, legacy=True)
    if family == 'mace':
        assert resolve_model(path) == (str(path), 'mace')
    else:
        assert resolve_model(path) == (str(path), 'dpa4c')


def test_release_spec_retains_mace_transforms(tmp_path, monkeypatch):
    import erstream.models.loader as loader
    path = checkpoint(tmp_path)
    calls = []
    def fake(path, **kwargs):
        calls.append(kwargs)
        return 'engine', {}
    monkeypatch.setattr(loader, '_load_mace', fake)
    kernel_set = {'radial': {'signature': 'frozen'}}
    spec = ModelSpec(str(path), 'fp64', False, None, kernel_set, family='mace')
    restored = ModelSpec(**pickle.loads(pickle.dumps(spec.as_dict())))
    assert restored == spec
    assert restored.load('cpu') == ('engine', {'model_family': 'mace'})
    assert calls == [dict(precision='fp64', cueq=False, device='cpu', head=None,
                          kernels=kernel_set)]


def test_dpa_spec_refuses_explicit_mace_transforms(tmp_path):
    path = checkpoint(tmp_path, family='dpa4c')
    with pytest.raises(ValueError, match='MACE-only'):
        ModelSpec(str(path), family='dpa4c', kernels={}).load('cpu')


def test_release_yaml_performance_options(tmp_path):
    p = tmp_path / 'performance.yaml'
    p.write_text('''model: m
input: a
evaluator:
  model_family: mace
  pair_schedule: multi_hop
  kernels: {}
  execution_schedule: general
  tile_shape: grid
  cuda_graphs: false
''')
    cfg = read_config(p)
    assert cfg['evaluator']['pair_schedule'] == 'multi_hop'
    assert cfg['evaluator']['cuda_graphs'] is False
