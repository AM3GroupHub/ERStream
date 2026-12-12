<p align="center">
  <img alt="ERStream" src="https://raw.githubusercontent.com/AM3GroupHub/ERStream/main/docs/assets/erstream-banner.png" width="820">
</p>

<h3 align="center">Charge-aware machine-learning molecular dynamics at device scale</h3>

<p align="center">
  <a href="https://github.com/AM3GroupHub/ERStream/blob/main/LICENSE"><img alt="License: LGPL-3.0-or-later" src="https://img.shields.io/badge/license-LGPL--3.0--or--later-blue"></a>
  <a href="https://github.com/AM3GroupHub/ERStream/blob/main/docs/user-guide.md"><img alt="Documentation" src="https://img.shields.io/badge/docs-user%20guide-0A7BBB"></a>
  <a href="https://github.com/AM3GroupHub/ERStream/blob/main/CITATION.cff"><img alt="Cite ERStream" src="https://img.shields.io/badge/cite-CITATION.cff-6E5494"></a>
  <a href="https://github.com/AM3GroupHub/mace-er"><img alt="MACE-ER models: mace-er" src="https://img.shields.io/badge/MACE--ER-mace--er-181717?logo=github"></a>
  <a href="https://github.com/AM3GroupHub/deepmd-lr"><img alt="DPA4C-ER models: deepmd-lr" src="https://img.shields.io/badge/DPA4C--ER-deepmd--lr-181717?logo=github"></a>
  <a href="https://arxiv.org/abs/2611.37665"><img alt="arXiv: 2611.37665" src="https://img.shields.io/badge/arXiv-2611.37665-B31B1B?logo=arxiv&logoColor=white"></a>
</p>

<p align="center">
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="https://github.com/AM3GroupHub/ERStream/blob/main/docs/user-guide.md">User guide</a> ·
  <a href="https://github.com/AM3GroupHub/ERStream/blob/main/docs/advanced-usage.md">Advanced usage</a> ·
  <a href="https://github.com/AM3GroupHub/ERStream/blob/main/docs/dpa4c-er.md">DPA4C-ER</a> ·
  <a href="#citation">Citation</a>
</p>

---

**ERStream** is a GPU execution engine for long-range machine-learning interatomic potentials with learned charges. It evaluates energies, forces, stress and the pair-response tensor Z\*(pair) behind Born effective charges **at every molecular dynamics step**, for systems far larger than a whole-system evaluation fits on one GPU, with periodic (SPME) and isolated (free-space) boundaries, on one GPU or on the GPUs of one node.

## How it works

Charge-aware potentials couple every local network evaluation to one global electrostatic solve. Keeping all neural activations alive across that solve is what limits system size. ERStream treats the solve as a barrier: it streams spatial tiles through the network, keeps only one charge and one electrostatic adjoint per atom across the barrier, and rematerializes each tile afterwards for forces, stress and Z\*(pair).

Tiles carry exact receptive-field halos, so results match a whole-system evaluation up to floating-point summation order. The Z\*(pair) method is chosen from the model architecture: one-hop for receiver-local models such as MACE-ER-T1 and DPA4C-ER, multi-hop for message-passing models such as MACE-ER-T2.

## At a glance

| | |
|---|---|
| **Models** | MACE-ER (one- and two-layer MACE with learned charges) via [mace-er](https://github.com/AM3GroupHub/mace-er); DPA4C-ER via the bundled DeePMD-kit plugin ([plugins/deepmd-lr](https://github.com/AM3GroupHub/ERStream/tree/main/plugins/deepmd-lr)) |
| **Outputs every step** | energy, forces, stress/virial, learned charges, Z\*(pair) (all nine components) |
| **Boundaries** | fully periodic (SPME), slab, isolated (free space); optional uniform external field |
| **Dynamics** | NVE, NVT (Langevin, Nosé–Hoover chain), NPT/NPH (MTK), FIRE2 cell relaxation |
| **Precision** | mixed by default (FP32 network; FP64 geometry, readouts, electrostatics and accumulation); FP64 for reference runs |
| **Scaling** | automatic tile and memory planning, streamed topology for very large systems, single-node multi-GPU |
| **Hardware** | NVIDIA GPUs; MACE-ER with CUDA 13, DPA4C-ER with CUDA 12 (V100) or 12.8 and later (H100, RTX 5090, B200) |
| **Interfaces** | Python API, ASE calculator, YAML command line (`erstream plan`, `erstream run`) |

## Installation

ERStream requires Python 3.12. MACE-ER installs from [PyPI](https://pypi.org/project/erstream/) and runs with CUDA 13 (the `cueq-cu13` extra and the PyTorch 2.11 CUDA 13 wheels). The pinned `mace-er` source is not on PyPI; install it first:

```bash
python -m pip install 'git+https://github.com/AM3GroupHub/mace-er.git@d0403b1c7e2b416d946c7e5922b0272069f930ff'
python -m pip install 'erstream[mace,cueq,cueq-cu13]==0.1.2'
```

### From source

For MACE-ER, from a source checkout:

```bash
python -m pip install 'git+https://github.com/AM3GroupHub/mace-er.git@d0403b1c7e2b416d946c7e5922b0272069f930ff'
python -m pip install '.[mace,cueq,cueq-cu13]'
```

DPA4C-ER still requires a source checkout: its plugin ([plugins/deepmd-lr](https://github.com/AM3GroupHub/ERStream/tree/main/plugins/deepmd-lr)) is not published on PyPI, the dependency constraints live in `configs/dpa4c`, and the native operators are built from the checkout. In a separate environment, from the repository root:

```bash
python -m pip install -c configs/dpa4c/constraints/toolkit-ops-060.txt '.[dpa4c]' ./plugins/deepmd-lr
```

ERStream's public `dpa4c` backend executes charge-only DPA4C-ER models.
Then follow the [native build instructions](https://github.com/AM3GroupHub/ERStream/blob/main/docs/dpa4c-er.md#native-builds) before using optimized DPA4C-ER execution. Only load trusted checkpoints: loading PyTorch checkpoints may execute code.

## Quick start

```python
import torch
from ase.io import read
from erstream import build_evaluator

if __name__ == "__main__":
    atoms = read("structure.extxyz")               # fully periodic structure
    ev = build_evaluator("model.model", atoms, devices=[0],
                         compute_born=True, compute_virial=True)
    try:
        r = torch.as_tensor(atoms.positions, device=ev.home, dtype=torch.float64)
        energy, forces = ev(r)                     # eV, eV/Å
        stress = ev.stress                         # eV/Å³
        z_pair = ev.results["born"]                # Z*(pair), units of e
    finally:
        ev.close()
```

Or plan and run MD from a YAML file (see [examples](https://github.com/AM3GroupHub/ERStream/tree/main/examples)):

```bash
erstream plan config.yaml
erstream run config.yaml
```

Keep evaluator construction inside the `__main__` guard for multi-GPU scripts, whose workers use multiprocessing spawn.

## Documentation

| Guide | Contents |
|---|---|
| [User guide](https://github.com/AM3GroupHub/ERStream/blob/main/docs/user-guide.md) | how it works, supported models and features, configuration reference, precision, testing |
| [Advanced usage](https://github.com/AM3GroupHub/ERStream/blob/main/docs/advanced-usage.md) | performance options, tile shapes, slab boundaries and ASE, short-range models, Hessian-vector products, seed builder |
| [Periodic virial and cell dynamics](https://github.com/AM3GroupHub/ERStream/blob/main/docs/npt-virial.md) | stress conventions, NPT/NPH and cell relaxation |
| [DPA4C-ER](https://github.com/AM3GroupHub/ERStream/blob/main/docs/dpa4c-er.md) | installation, native builds, options, outputs, multi-GPU execution |
| [Changelog](https://github.com/AM3GroupHub/ERStream/blob/main/CHANGELOG.md) | release notes |

## Citation

If you use ERStream, please cite the [paper](https://arxiv.org/abs/2611.37665) and the model packages used in your workflow:

```bibtex
@misc{yu2026erstream,
  title         = {Scaling charge-aware machine learning molecular dynamics through memory-bounded {GPU} streaming},
  author        = {Yu, Xiaoyun and Chen, Yicheng and Zhong, Peichen},
  year          = {2026},
  eprint        = {2611.37665},
  archivePrefix = {arXiv},
  primaryClass  = {physics.comp-ph},
  url           = {https://arxiv.org/abs/2611.37665}
}
```

Citation metadata for the software and the paper is in [CITATION.cff](https://github.com/AM3GroupHub/ERStream/blob/main/CITATION.cff) (GitHub: *Cite this repository*).

## License

ERStream code and its modifications to the bundled deepmd-lr plugin are LGPL-3.0-or-later.
The distribution also retains Apache-2.0 components and upstream MIT deepmd-lr code
(`LGPL-3.0-or-later AND Apache-2.0 AND MIT`). See [LICENSE](https://github.com/AM3GroupHub/ERStream/blob/main/LICENSE), [COPYING](https://github.com/AM3GroupHub/ERStream/blob/main/COPYING), [NOTICE](https://github.com/AM3GroupHub/ERStream/blob/main/NOTICE) and [component licenses](https://github.com/AM3GroupHub/ERStream/tree/main/licenses).

## Contributing

Contributions are welcome; see [CONTRIBUTING.md](https://github.com/AM3GroupHub/ERStream/blob/main/.github/CONTRIBUTING.md). Report security issues as described in [SECURITY.md](https://github.com/AM3GroupHub/ERStream/blob/main/.github/SECURITY.md).
