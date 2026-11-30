# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Prepare native sources by default; --execute explicitly enables compilation."""
import argparse
import json
from pathlib import Path
from erstream.backends.dpa4c.config import DPA4CConfig
from erstream.backends.dpa4c.build import inspect_toolchain, prepare_native, execute_native
from erstream.backends.dpa4c.resources import PROFILES


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', choices=('sto', 'water'), required=True)
    parser.add_argument('--role', choices=('candidate', 'readout'), required=True)
    parser.add_argument('--profile', choices=PROFILES, required=True)
    parser.add_argument('--resources', type=Path)
    parser.add_argument('--node-tile', type=int, choices=(32768,65536), default=32768)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--toolchain-json', type=Path, help='Preparation only: supplied tool identities')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if args.execute and (args.prepare_only or args.toolchain_json):
        parser.error('execution requires observed tools and cannot be prepare-only')
    tools = json.loads(args.toolchain_json.read_text()) if args.toolchain_json else inspect_toolchain()
    directory = prepare_native(args.family, args.role, args.profile, tools,
                               resources=args.resources, cache=args.cache,
                               config=DPA4CConfig(node_tile=args.node_tile, hardware_profile=args.profile))
    if args.execute:
        execute_native(directory)
    print(json.dumps({'status': 'built' if args.execute else 'prepared', 'build_key': directory.name}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
