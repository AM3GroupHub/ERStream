# deepmd-lr model plugin

This directory bundles the deepmd-lr plugin for DPA4C-ER and DPA4-ER models. It is maintained
and released with ERStream; upstream code and ERStream modifications retain the
licenses described below.

Upstream: [AM3GroupHub/deepmd-lr](https://github.com/AM3GroupHub/deepmd-lr),
commit `64ac787bb3f75a9cf7f3d826d4318f42c8b125db`, with ERStream execution
adaptations retained. Toolkit-Ops 0.5.0 is the supported dependency profile.

## What it provides

- The `deepmd_lr` Python package: a DeePMD-kit 3.2.0 `pt_expt` plugin that
  registers DPA4C-ER and DPA4-ER models with learned charge, dipole and quadrupole
  heads, periodic PME and isolated/slab electrostatics, ZBL, Born effective
  charges, Hessian rows, shared DPA4 branches, and training/compression hooks.
  ERStream's public backend executes charge-only DPA4C-ER models. DPA4-ER
  uses the `deepmd_lr` plugin interfaces.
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
python -m pip install -c configs/dpa4c/constraints/toolkit-ops-050.txt '.[dpa4c]' ./plugins/deepmd-lr
```

ERStream checks the installed plugin against the per-file hashes recorded in
`src/erstream/backends/dpa4c/source-manifest.json` before loading a model, and
refuses a plugin whose source differs. See `configs/dpa4c/README.md` for the dependency
profile.

The `dpa4` extra selects the same dependency stack for DPA4-ER. Replace
`.[dpa4c]` with `.[dpa4]` in the command above.

## Tests

In the DPA4C environment, from the ERStream source root:

```bash
python -m pytest plugins/deepmd-lr/tests
```

ERStream's own test run collects these tests when DeePMD-kit and Toolkit-Ops are
installed.

## License

Upstream deepmd-lr code at the commit above is MIT-licensed, Copyright (c) 2026
the AM3 group, National University of Singapore. `LICENSE` retains its complete
permission and warranty notice.

ERStream modifications and ERStream-only modules are LGPL-3.0-or-later,
Copyright (c) 2026 Xiaoyun Yu and ERStream contributors. `LICENSE.ERStream` and
`COPYING` retain the LGPL and incorporated GPL texts. Mixed files identify
upstream MIT code and LGPL-3.0-or-later ERStream modifications; the package's
license expression records both components as `MIT AND LGPL-3.0-or-later`.
