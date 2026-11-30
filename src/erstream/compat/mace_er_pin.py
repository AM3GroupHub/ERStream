# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""The one mace-er source ERStream is qualified against.

mace-er keeps version 0.0.1 across commits, so the pin is a set of file hashes of AM3GroupHub/mace-er at commit
d0403b1. ERStream replaces a few mace-er internals at run time (owner-pruned forward, PME reciprocal sum); those
replacements are exact only for this source, so any other source is refused unless the caller opts out explicitly.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

MACE_ER_COMMIT = "d0403b1c7e2b416d946c7e5922b0272069f930ff"

#: sha256 of the mace-er files whose internals ERStream relies on, at MACE_ER_COMMIT.
MACE_ER_FILES = {
    "__init__.py": "fb3d47e38bcfa30a0df994081377a899d484ac18768f0bcfd7328e73687cfe2a",
    "lr/term.py": "996161818bb6f86f8a513f732970e202818b9293f269b5cd433464306fc6420f",
    "lr/system.py": "763ca73e686697008d107fe13b407cb2de229f205656f27e727a054bb2f517e1",
    "model/graph.py": "9ea3cea089c57e58aa66e5318fa7fd0f5958b9badc333da5f4b9f105861c406a",
    "model/lr_model.py": "00d44186ef8642b31971e559e9bdec01e22cec610fadf98da4a4ee39f3125aa5",
    "model/locality.py": "886ffb28c091de6253ca55387a74189f2c12410b293ac181b05c1eee91febccf",
    "nvalchemi/driver.py": "48a5d55ff865a94fded996ccaf5aadacd5583a833bd97d9f07fe02d9977891ad",
    "nvalchemi/model_api.py": "3234a6e7df0b0d0e91d04402a33f0728f46fd04d0db6e44814cf4b08cee9cf27",
    "cueq.py": "0e8fadd672616a45471e334caf330c2d9f3ae86703b4c5273db3822c1e68320a",
    "io.py": "e5932633be315a6b43743e5ce516cfb6f6a4cf40434f7125417f4ad9dbff8e8f",
    "fitting/charge.py": "ea8cbe023ac4ac271025cd936e744e07ef8c0fc1e3f5aa798a0038ef335c9d0e",
    "nvalchemi/md.py": "34bad1b43a99c2daa3d003b76e7f6f04f6c1c967f890ec467fa1152b905a37ee",
    "nvalchemi/optimize.py": "eaf0485cdd9ed3204c5fd7c06ffc6f228a2b7686c5511bd5fa88f6f17c3c75ea",
    "nvalchemi/thermo.py": "a38bf414c11b10a9481831e9a8b88ed622b4aa96c0c2862862f4607273d0799a",
}


def mismatches(package_dir: str | Path) -> dict[str, str]:
    """Files under `package_dir` (the mace_er package directory) that differ from the pin: {file: reason}."""
    root = Path(package_dir)
    out = {}
    for rel, want in MACE_ER_FILES.items():
        path = root / rel
        if not path.is_file():
            out[rel] = "missing"
            continue
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != want:
            out[rel] = f"sha256 {got[:12]} != {want[:12]}"
    return out


def check_mace_er(strict: bool = True) -> list[str]:
    """Verify the imported mace_er against the pin. Raises on a mismatch when strict, else returns the differences."""
    import mace_er

    bad = mismatches(Path(mace_er.__file__).resolve().parent)
    lines = [f"{k}: {v}" for k, v in sorted(bad.items())]
    if bad and strict:
        raise RuntimeError(
            f"mace_er at {Path(mace_er.__file__).resolve().parent} is not mace-er {MACE_ER_COMMIT[:7]}:\n  "
            + "\n  ".join(lines)
            + "\nInstall the pinned source (see README) or pass strict=False to run unqualified."
        )
    return lines
