# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Family selection without importing model plugins or executing checkpoint code."""
from collections import OrderedDict
import hashlib
import io
import json
from pathlib import Path
import pickle
import zipfile


# Import paths only: importing this registry never imports either model family.
BACKENDS = {'mace': 'erstream.models.loader:_load_mace', 'dpa4c': 'erstream.backends.dpa4c.backend:load_model'}


def check_family(family):
    if family not in ('auto', *BACKENDS):
        raise ValueError('model_family must be mace, dpa4c or auto')


def require_backend(family):
    check_family(family)
    if family in BACKENDS and BACKENDS[family] is None:
        raise RuntimeError(f'{family} backend is not available in this build')


class _Object:
    """Inert stand-in for pickle globals; never runs a checkpoint's functions."""
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)


class _Inspect(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ('collections', 'OrderedDict'):
            return OrderedDict
        if module in ('builtins', '__builtin__') and name == 'set':
            return set
        return _Object

    def persistent_load(self, pid):
        return _Object if pid[0] == 'module' else _Object()


def _checkpoint_families(path):
    # Inspect tensor-free object metadata with inert globals. Neither format
    # reconstructs storages, imports plugins or calls checkpoint functions.
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist() if n.endswith('/data.pkl') or n == 'data.pkl']
            if len(names) != 1:
                return set()
            obj = _Inspect(io.BytesIO(archive.read(names[0]))).load()
    else:
        with Path(path).open('rb') as stream:
            if stream.read(1) != b'\x80':
                return set()
            stream.seek(0)
            # Legacy torch.save: magic number, protocol, system info, object.
            if _Inspect(stream).load() != 0x1950a86a20f9469cfc6c:
                return set()
            _Inspect(stream).load()
            _Inspect(stream).load()
            obj = _Inspect(stream).load()
    families = set()
    modules = getattr(obj, '_modules', {})
    if (isinstance(modules, dict) and {'node_embedding', 'interactions', 'readouts'} <= modules.keys()
            and ('r_max' in getattr(obj, '_buffers', {}) or hasattr(obj, 'r_max'))):
        families.add('mace')
    if isinstance(obj, dict):
        model = obj.get('model', {})
        extra = model.get('_extra_state', {}) if isinstance(model, dict) else {}
        if isinstance(extra, dict) and isinstance(extra.get('model_params'), dict):
            params = extra['model_params']
            branches = params.get('model_dict', {'Default': params})
            shared = params.get('shared_dict', {})
            for branch in branches.values():
                if not isinstance(branch, dict):
                    continue
                descriptor = branch.get('descriptor', {})
                if isinstance(descriptor, str):
                    descriptor = shared.get(descriptor, {})
                if (isinstance(descriptor, dict) and descriptor.get('type') == 'dpa4c'
                        and branch.get('type') == 'dp_lr' and isinstance(branch.get('long_range'), dict)):
                    families.add('dpa4c')
    return families


def resolve_model(path, family='auto', *, strict=True):
    """Return (checkpoint path, family), checking manifest and structural agreement.

    A manifest is a JSON mapping with schema ``erstream.model.v1``, ``family``,
    ``checkpoint`` (relative to the manifest) and ``checkpoint_sha256``. Its
    suffix is irrelevant. Unrecognized checkpoints need an explicit family.
    ``strict=False`` permits unresolved auto only for factory preflight; the
    actual loader always resolves strictly before loading a model.
    """
    check_family(family)
    path = Path(path)
    declared = None
    with path.open('rb') as stream:
        is_manifest = stream.read(1) in (b'{', b' ', b'\n', b'\t', b'\r')
    if is_manifest:
        manifest = json.loads(path.read_text())
        if not isinstance(manifest, dict) or manifest.get('schema') != 'erstream.model.v1':
            raise ValueError('expected model manifest schema erstream.model.v1')
        declared = manifest.get('family')
        if declared not in ('mace', 'dpa4c'):
            raise ValueError('manifest family must be mace or dpa4c')
        path = path.parent / manifest['checkpoint']
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != manifest.get('checkpoint_sha256'):
            raise ValueError('model manifest checkpoint SHA256 mismatch')
    detected = _checkpoint_families(path)
    evidence = detected | ({declared} if declared else set()) | ({family} if family != 'auto' else set())
    if len(evidence) > 1:
        raise ValueError('ambiguous or conflicting model family; specify an explicit evaluator.model_family '
                         'and ensure manifest and checkpoint agree')
    if not evidence:
        if strict:
            raise ValueError('unknown or ambiguous model family; specify an explicit evaluator.model_family: mace or dpa4c')
        return str(path), 'auto'
    selected = evidence.pop()
    require_backend(selected)
    return str(path), selected
