# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Generate the allowlisted source tree used by source checkouts and wheels.

Run with the package installed, or PYTHONPATH=src from the checkout.
"""
import argparse
from pathlib import Path
from erstream.backends.dpa4c.resources import generate_resources


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args(argv)
    destination = args.output or args.root / 'src/erstream/backends/dpa4c/_resources'
    rows = generate_resources(args.root, destination, check=args.check)
    print(f'{len(rows)} verified source resources')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
