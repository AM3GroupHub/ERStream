# Changelog

## Unreleased

- **Toolkit-Ops.** The MACE and DPA4C profiles and bundled DeePMD plugin use Toolkit-Ops 0.6.0.
  The plugin uses the upstream triclinic multipole PME grid and picks up the corrected
  compiled multipole PME gradients and FIRE2 step updates.
- **mace-er pin.** The MACE profile is qualified against mace-er a69c08b, the first commit that accepts
  Toolkit-Ops 0.6. The two pinned files that changed differ only in version strings; results are unchanged.

## 0.1.2 (2026-12-06)

- **Packaging.** The optional extras are limited to the supported `mace`, `dpa4c`, `cueq` and `cueq-cu13`
  profiles; package and plugin descriptions match the models the public backends execute.

## 0.1.1 (2026-12-05)

- **Global PyTorch state.** Loading a MACE-ER checkpoint no longer leaves the process default dtype at FP64 or
  TF32 disabled; the previous settings are restored after loading. Results are unchanged.
- **Device selection.** Radial-table and segment-reduction Triton kernels launch on the device of their inputs, so
  a single-process run on a GPU other than the current one no longer launches on the wrong device.
- **Resource planner.** A probe that fails with an error other than out-of-memory or a planner refusal is no longer
  hidden behind the unmeasured fallback: the planner raises when no probe succeeds and warns otherwise.
- **Packaging.** The `dpa4c` extra no longer requires `deepmd-lr` by name; install the plugin from
  `plugins/deepmd-lr` as documented. The wheel ships the plugin's MIT license, and the version is defined once in
  `erstream.__version__`.
- **Bundled licenses.** Preserve upstream deepmd-lr's MIT notice in its `LICENSE` and
  identify ERStream modifications as LGPL-3.0-or-later in NOTICE and package metadata.
- **DeePMD plugin.** The bundled plugin lives in `plugins/deepmd-lr`.
- **DPA4C CPU replay.** Refuse PME reciprocal caches on a different device before entering
  Toolkit-Ops native kernels, and keep the CPU rank fixture on CPU on GPU hosts.
- **DPA4C-ER.** Sync the bundled deepmd-lr plugin to upstream `64ac787`, retaining ERStream
  execution adaptations and adding multipole, isolated/slab, ZBL, and Hessian support
  in the plugin. The ERStream backend uses charge-only DPA4C models and Toolkit-Ops 0.5.0.
- **Multi-head models.** Multi-head MACE models load in mixed precision with the default kernels when `head` is given.
- **FP64 accuracy.** FP64 cuEquivariance results no longer lose accuracy when a mixed-precision model was loaded
  earlier in the same process. Mixed-precision results can change slightly, within FP32 rounding.
- **Small systems.** Automatic planning no longer fails when the memory probe of a small system cannot resolve
  per-atom growth (for example, 768 atoms with Z*(pair)). It uses a conservative bound for that system only.
- **Memory estimates.** A saved estimate is no longer reused for a larger system than the one it was measured on.
  Automatic planning measures again instead; `erstream plan` uses its conservative default.
- **Multi-GPU without cuEquivariance.** Model signatures no longer depend on the GPU number. Mixed-precision
  MACE-ER runs with `cueq=False` and kernels could stop with a signature mismatch on several GPUs. Signatures with
  `cueq=False` change, so regenerate saved ones; those of the tested MACE-ER models with cuEquivariance do not.
- **Documentation.** The README and citation metadata link to the paper (arXiv:2611.37665). The guides
  recommend comparisons with an FP64 reference where needed.

## 0.1.0

Initial release. ERStream evaluates long-range machine-learning interatomic potentials with learned charges
on one GPU or on the GPUs of one node, partitioning each force call at the global electrostatic solve.

- **Models.** MACE-ER (MACE-ER-T1, MACE-ER-T2) through the pinned mace-er package, short-range MACE models,
  and DPA4C-ER through the bundled DeePMD-kit plugin in `plugins/deepmd-lr`.
- **Observables.** Energies, forces, periodic virial and stress, learned charges and the nine-component pair
  response Z*(pair) behind Born effective charges on every step; optional uniform external field; opt-in
  per-term and per-atom energy reporting.
- **Boundaries and solvers.** Periodic smooth PME (lean single-GPU storage and slab-distributed multi-GPU),
  restricted slabs with two periodic axes, and exact or split free-space electrostatics for isolated systems.
- **Z*(pair) method by architecture.** `one_hop` for receiver-local models (MACE-ER-T1, DPA4C-ER) and
  `multi_hop` for multi-hop models (MACE-ER-T2), resolved once and used by every execution mode.
- **Precision.** Mixed precision by default (FP32 network, FP64 geometry, readouts and electrostatics), FP64
  for reference runs, and experimental FP32.
- **Kernels and schedules.** Compiled epilogues for mixed MACE-ER-T2 and radial lookup tables for one-hop
  models (MACE-ER-T1) by default, each checked against the exact network at load; the compact SPME schedule is
  selected automatically when a run is eligible. Every default is recorded in the run plan and can be changed
  with `kernels` and `execution_schedule`.
- **Memory and planning.** Automatic tile and memory planning with grid, Morton or recursive-bisection tile
  shapes, streamed topology, bounded PME temporaries and single-node multi-GPU execution.
- **Interfaces.** Python API, ASE calculator, and the `erstream` command line for planning, MD, minimization
  and FP64 equivalence gates.
