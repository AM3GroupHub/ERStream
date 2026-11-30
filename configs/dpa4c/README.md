# DPA4C source and dependency profiles

MACE remains the default model family. Install it with `python -m pip install '.[mace]'`
(or `.[mace,cueq,dev]` for development). Its Toolkit-Ops 0.5.0 and e3nn 0.4.4
pins are unchanged. Common dependencies are in the base package; model-specific
dependencies are in extras, so a bare `pip install .` installs only the common
stack.

Use a **separate Python 3.12 environment** for the DPA4C-ER reference profile. From the
repository root:

```bash
python -m pip install -c configs/dpa4c/constraints/toolkit-ops-041.txt '.[dpa4c]' ./plugins/dpa4c-er
```

`plugins/dpa4c-er` is the DPA4C-ER model plugin shipped with ERStream (import
package `deepmd_lr`). Install it from that path in the same resolver transaction;
its version number alone is not an identity check.
`src/erstream/backends/dpa4c/source-manifest.json` records each plugin file's hash
(regenerate it with `tools/dpa4c/update_manifest.py`), and ERStream verifies the
installed plugin against those hashes before loading a model. No interpreter path
injection is used.

The DPA extra pins e3nn 0.6.0. The plugin does not import or declare e3nn directly,
but DeepMD-kit 3.2.0's `torch` extra requires e3nn >=0.5.9 (and its Torch descriptor
registry includes e3nn users), so the upstream extra is used instead of assuming all
transitive Torch dependencies are optional. This cannot be combined with MACE's e3nn
0.4.4 pin. Do not use `--no-deps` to force a combined environment. DPA4C-ER with
Toolkit-Ops 0.5.0 is not supported yet.

`toolkit-ops-041.txt` pins direct dependencies; it is not a fully resolved transitive
lock. CPU CI resolves the MACE (Toolkit-Ops 0.5.0) and DPA4C-ER (Toolkit-Ops 0.4.1)
profiles independently. Successful installation does not by itself validate
execution, numerical fidelity or performance.

Checkpoints are external. EMA weights are an explicit checkpoint selection, never a
source rewrite or an automatic latest-file search; the SHA-256 of the reference STO
and water checkpoints is recorded in the source manifest. Loaders verify the selected
hash and rebuild compression, fitting and pair tables from the live weights. No model,
dataset or compiled library is included.

Native CUDA sources are delivered as source only under LGPL-3.0-or-later; see
[docs/dpa4c-er.md](../../docs/dpa4c-er.md) for build instructions.
