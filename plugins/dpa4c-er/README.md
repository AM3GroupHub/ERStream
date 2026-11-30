# DPA4C-ER model plugin

This directory is the DPA4C-ER model plugin shipped with ERStream. It is part of
ERStream, maintained and released with it, and covered by the same license.

## What it provides

- The `deepmd_lr` Python package: a DeePMD-kit 3.2.0 `pt_expt` plugin that
  registers the DPA4C-ER model type (learned-charge fitting head, PME long-range
  energy through NVIDIA ALCHEMI Toolkit-Ops, Born effective charges) and its
  training and compression hooks.
- An ASE calculator (`deepmd_lr.ase`) and the partitioned Toolkit-Ops evaluator
  (`deepmd_lr.nvalchemi`) that ERStream's DPA4C backend drives.
- `scripts/graft_short_range.py`, which builds a long-range starting checkpoint
  from a trained short-range one.

The import package `deepmd_lr`, the distribution name `deepmd-lr` 0.1.0 and the
`deepmd.pt_expt` entry point keep their names, because DeePMD-kit plugin loading
and existing DPA4C-ER checkpoints refer to them.

## Installation

Install the plugin together with ERStream's DPA4C extra, in one resolver
transaction and a separate Python 3.12 environment, from the ERStream source
root:

```bash
python -m pip install -c configs/dpa4c/constraints/toolkit-ops-041.txt '.[dpa4c]' ./plugins/dpa4c-er
```

ERStream checks the installed plugin against the per-file hashes recorded in
`src/erstream/backends/dpa4c/source-manifest.json` before loading a model, and
refuses a plugin whose source differs. See `configs/dpa4c/README.md` for the dependency
profile.

## Tests

In the DPA4C environment, from the ERStream source root:

```bash
python -m pytest plugins/dpa4c-er/tests
```

ERStream's own test run collects these tests when DeePMD-kit and Toolkit-Ops are
installed.

## License

LGPL-3.0-or-later, as for ERStream. `LICENSE` and `COPYING` are copies of the
ERStream root license texts, kept here so that a plugin wheel carries them.
