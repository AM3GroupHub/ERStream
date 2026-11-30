# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Generate or check the DPA4C-ER source manifest.

The manifest (src/erstream/backends/dpa4c/source-manifest.json) records the SHA-256
of every shipped DPA4C-ER plugin and native source file, the upstream origin and
license of the verbatim third-party test fixtures, and the reference dependency
profile. ERStream verifies an installed plugin against it before loading a model.

    python tools/dpa4c/update_manifest.py           # rewrite the manifest
    python tools/dpa4c/update_manifest.py --check   # exit 1 if it is out of date

The script reads only the source tree; it does not import ERStream or the plugin.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = 'src/erstream/backends/dpa4c/source-manifest.json'
SCHEMA = 'erstream-dpa4c-source-manifest-v1'
PLUGIN = 'plugins/dpa4c-er'
NATIVE = 'native/dpa4c'
PLUGIN_SUFFIXES = {'.py', '.toml', '.md', ''}
NATIVE_SUFFIXES = {'.cu', '.cuh', '.h', '.json'}
IGNORED_PARTS = {'__pycache__', 'build', 'dist'}

_OPS041 = ('nvalchemi-toolkit-ops', '0.4.1')
_OPS050 = ('nvalchemi-toolkit-ops', '0.5.0')
_PME = 'nvalchemiops/torch/interactions/electrostatics/pme.py'
_SPLINE = 'nvalchemiops/torch/spline.py'
# Verbatim third-party files kept as CPU test fixtures: destination ->
# (package, version, upstream path, license, extent).
THIRD_PARTY = {
    'tests/fixtures/dpa4c/nvalchemiops/neighbors/cell_list/kernels.py':
        (*_OPS041, 'nvalchemiops/neighbors/cell_list/kernels.py', 'Apache-2.0', 'complete file'),
    'tests/fixtures/dpa4c/nvalchemiops/neighbors/cell_list/launchers.py':
        (*_OPS041, 'nvalchemiops/neighbors/cell_list/launchers.py', 'Apache-2.0', 'complete file'),
    'tests/fixtures/dpa4c/nvalchemiops/torch/neighbors/cell_list.py':
        (*_OPS041, 'nvalchemiops/torch/neighbors/cell_list.py', 'Apache-2.0', 'complete file'),
    'tests/fixtures/dpa4c/deepmd/pt/model/atomic_model/base_atomic_model.py':
        ('deepmd-kit', '3.2.0', 'deepmd/pt/model/atomic_model/base_atomic_model.py', 'LGPL-3.0-or-later',
         'complete file'),
    'tests/fixtures/dpa4c/toolkit_profiles/ops041_pme.txt':
        (*_OPS041, _PME, 'Apache-2.0', 'license notice and selected function definitions'),
    'tests/fixtures/dpa4c/toolkit_profiles/ops041_spline.txt':
        (*_OPS041, _SPLINE, 'Apache-2.0', 'license notice and selected function definitions'),
    'tests/fixtures/dpa4c/toolkit_profiles/ops050_pme.txt':
        (*_OPS050, _PME, 'Apache-2.0', 'license notice and selected function definitions'),
    'tests/fixtures/dpa4c/toolkit_profiles/ops050_spline.txt':
        (*_OPS050, _SPLINE, 'Apache-2.0', 'license notice and selected function definitions'),
}

# Dependency profile and external checkpoints of the DPA4C-ER reference models.
REFERENCE_PROFILE = {
    'toolkit_ops': '0.4.1',
    'deepmd_kit': '3.2.0',
    'constraints': 'configs/dpa4c/constraints/toolkit-ops-041.txt',
    'model_plugin': {'path': PLUGIN, 'distribution': 'deepmd-lr', 'version': '0.1.0', 'import': 'deepmd_lr'},
    'checkpoints': {
        'sto': {'sha256': 'fa25fd85f32618248e13044809e509e780300d13299368565bf3de6295f528e8',
                'selection': 'explicit EMA weights', 'distributed': False},
        'water': {'sha256': '6f636b6eb50240541c128013396b9b4145eb0536a93b199bfb8b2e8b8ddd63b7',
                  'distributed': False},
    },
    'recipe': {'water_node_tile': 65536, 'sto_node_tile': 32768, 'fitting_subtile': 16384,
               'cell_list_max_nbins': 33554432},
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree(root: Path, folder: str, suffixes: set[str]) -> dict[str, str]:
    rows = {}
    for path in sorted((root / folder).rglob('*')):
        rel = path.relative_to(root)
        if not path.is_file() or IGNORED_PARTS & set(rel.parts) or any(
                p.endswith('.egg-info') for p in rel.parts):
            continue
        if path.is_symlink():
            raise ValueError(f'symlink in shipped sources: {rel.as_posix()}')
        if path.suffix in suffixes or path.name in {'LICENSE', 'COPYING'}:
            rows[rel.as_posix()] = sha256(path)
    return rows


def build(root: Path = ROOT) -> dict:
    root = Path(root)
    fixtures = []
    for dest, (package, version, upstream, license_, extent) in sorted(THIRD_PARTY.items()):
        if not (root / dest).is_file():      # fixtures are not part of every source distribution
            continue
        fixtures.append({'path': dest, 'sha256': sha256(root / dest), 'license': license_,
                         'upstream': {'package': package, 'version': version, 'path': upstream},
                         'extent': extent})
    return {
        'schema': SCHEMA,
        'plugin': {'path': PLUGIN, 'license': 'LGPL-3.0-or-later', 'files': _tree(root, PLUGIN, PLUGIN_SUFFIXES)},
        'native': {'path': NATIVE, 'license': 'LGPL-3.0-or-later', 'distribution': 'source only',
                   'files': _tree(root, NATIVE, NATIVE_SUFFIXES)},
        'third_party_fixtures': fixtures,
        'reference_profile': REFERENCE_PROFILE,
    }


def render(manifest: dict) -> str:
    return json.dumps(manifest, indent=2, sort_keys=False) + '\n'


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--check', action='store_true', help='fail if the manifest is out of date')
    args = parser.parse_args(argv)
    path = args.root / MANIFEST
    text = render(build(args.root))
    if args.check:
        if not path.is_file() or path.read_text() != text:
            print(f'{MANIFEST} is out of date; run tools/dpa4c/update_manifest.py', file=sys.stderr)
            return 1
        print(f'{MANIFEST} is up to date')
        return 0
    path.write_text(text)
    print(f'wrote {MANIFEST}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
