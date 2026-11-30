# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Fail-closed Toolkit-Ops source profiles. CPU support is not GPU qualification."""
import ast
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
from pathlib import Path
import textwrap

from .. import file_identity

REGISTRY = Path(__file__).with_name('toolkit-producers.json')


def registry():
    return json.loads(file_identity.read_text(REGISTRY))


def profile_identity(version='0.4.1'):
    data = registry()
    if version not in data['profiles']:
        raise ValueError('unknown Toolkit-Ops profile')
    return hashlib.sha256(json.dumps({'profile': data['profiles'][version],
        'registry_sha256': file_identity.sha256(REGISTRY)},sort_keys=True).encode()).hexdigest()


def verify_sources(version, root, *, for_execution=False):
    data = registry()
    if version not in data['profiles']:
        raise ValueError('unknown Toolkit-Ops profile')
    if for_execution and version != '0.4.1':
        raise ValueError('Toolkit-Ops 0.5.0 DPA execution is unqualified; a separate numerical gate is required')
    for name, expected in data['profiles'][version]['files'].items():
        path = Path(root) / name
        if path.is_symlink() or not path.is_file() or file_identity.sha256(path) != expected:
            raise ValueError('unknown Toolkit-Ops producer source: ' + name)
    return {'version': version, 'source_identity': profile_identity(version),
            'numerical_qualification': 'pending', 'execution_support': version == '0.4.1'}


_DISTRIBUTIONS = {}


def installed_version(name):
    """``importlib.metadata.version`` without a search-path scan per call.

    The version is parsed from one METADATA snapshot read between two equal stat
    identities; later calls reuse it while that identity holds. Reinstalling or
    removing the package rewrites or deletes that dist-info and repeats the full
    lookup. The cache assumes the interpreter's package search order is fixed for
    the process (it is never modified here); the pinned producer sources are
    still hashed separately by ``verify_sources``.
    """
    cached = _DISTRIBUTIONS.get(name)
    if cached is not None:
        try:
            if file_identity.stamp(cached[0]) == cached[1]:
                return cached[2]
        except OSError:
            pass
    _DISTRIBUTIONS.pop(name, None)
    distribution = importlib.metadata.distribution(name)
    folder = getattr(distribution, '_path', None)
    if folder is not None:
        metadata = Path(folder) / 'METADATA'
        try:
            before = file_identity.stamp(metadata)
            text = metadata.read_text(encoding='utf-8')
            if file_identity.stamp(metadata) == before:
                import email.parser
                version = email.parser.HeaderParser().parsestr(text).get('Version')
                if version:
                    _DISTRIBUTIONS[name] = (metadata, before, version)
                    return version
        except (OSError, UnicodeDecodeError):
            pass
    return distribution.version


def require_installed(version='0.4.1'):
    actual = installed_version('nvalchemi-toolkit-ops')
    if actual != version:
        raise ValueError('Toolkit-Ops installed/profile mismatch: ' + actual + ' versus ' + version)
    spec = importlib.util.find_spec('nvalchemiops')
    if spec is None or not spec.submodule_search_locations:
        raise ValueError('Toolkit-Ops producer package is missing')
    return verify_sources(version, next(iter(spec.submodule_search_locations)), for_execution=True)


def eligibility_reason(version='0.4.1', expected_identity=None):
    try:
        result = require_installed(version)
        if expected_identity is not None and expected_identity != result['source_identity']:
            raise ValueError('Toolkit-Ops profile source identity changed')
    except (ValueError, OSError, importlib.metadata.PackageNotFoundError) as error:
        return str(error)
    return None


def producer_source(function, name):
    """Read the actual unwrapped definition and allow only pinned ASTs/decorators.

    Preserve 0.4.1 inline stream scopes and 0.5.0's known decorators. Decorators
    stay in the source compiled by the lowering; globals come from unwrap().
    """
    original = inspect.unwrap(function)
    source = textwrap.dedent(inspect.getsource(original))
    return source, identify_producer(source, name)


def identify_producer(source, name):
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        raise ValueError("unknown Toolkit-Ops producer syntax") from error
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef) or tree.body[0].name != name:
        raise ValueError('unknown Toolkit-Ops producer definition')
    node = tree.body[0]; decorators = [ast.unparse(d) for d in node.decorator_list]
    node.decorator_list = []
    digest = hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()
    matches = []
    for version, profile in registry()['profiles'].items():
        expected = profile['functions'].get(name)
        if expected and digest == expected['ast_sha256'] and (decorators == expected['decorators'] or not decorators):
            matches.append(version)
    if len(matches) != 1:
        raise ValueError('unknown Toolkit-Ops producer source/decoration: ' + name)
    return matches[0]
