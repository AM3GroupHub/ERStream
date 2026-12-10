# ERStream user guide

Detailed reference for running ERStream: how the engine works, supported models and features, requirements, configuration, precision, and testing. For installation and a first run, see the [README](../README.md).

## How it works

A learned-charge potential has a local network, whose cost and memory grow with the number of atoms it holds at once, and a long-range electrostatic energy that couples every learned charge in the system. ERStream splits each force call at that coupling:

1. **Pass 1 (local).** The system is divided into spatial tiles. Each tile is evaluated on its owned atoms plus a halo as wide as the model's receptive field, so owned-atom outputs equal those of a whole-system evaluation up to floating-point summation order. Only the owner site energies and raw learned charges are kept.
2. **Global solve.** One long-range electrostatic solve runs over all N learned charges: SPME for periodic cells (with the slab correction for two periodic axes) or free-space electrostatics for isolated systems. It returns the long-range energy and the adjoint dE/dq for every atom.
3. **Pass 2 (local).** Each tile is rematerialized and its reverse pass is seeded with dE/dq, giving forces and, when requested, stress and the pair-response tensor Z*(pair).

Only per-atom scalars cross the barrier between the passes, so tiles can run in sequence on one GPU or be distributed over the GPUs of one node. The `response` option can instead keep pass-1 graphs (`retain`); the default `auto` decides under planner admission. MACE-ER models use this schedule throughout. DPA4C-ER uses it for tiled reference and multi-GPU reference execution; its optimized single-GPU path is a compiled whole-system pipeline.

## Supported models

| Model | Required inputs and scope |
|---|---|
| MACE-ER-T2 | Two-interaction MACE model with learned charges; trusted checkpoint, supported elements/head, structure, and the pinned `mace-er` source. General pair response supports its multi-hop receptive field. Eligible mixed models use compiled epilogues by default. |
| MACE-ER-T1 | One-interaction MACE model with learned charges; the same MACE dependencies and inputs. Z*(pair) runs the one-hop method (one charge VJP per tile) in every execution mode: stored or streamed topology, single- and multi-GPU. |
| DPA4C-ER | Trusted compatible checkpoint, type map, and the pinned DeepMD-LR plugin. Requires a fully periodic, right-handed, fixed cell. Optimized execution requires freshly built native artifacts and an explicit hardware profile; multi-GPU execution requires `dpa4c.execution: reference`. |

Supply model weights and structures separately. DPA4C accepts its own `dpa4c` settings and rejects MACE-specific tiles, pair schedules, `kernels`, and planner overrides. See the [DPA4C-ER guide](dpa4c-er.md) for installation, native builds, options and multi-GPU execution.

### Supported features

| Model | Periodic (SPME) | Isolated | Slab | Multi-GPU | Z*(pair) every step | Stress / NPT | External field | FP64 / mixed |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| MACE-ER-T2 | Yes | Yes | Yes<sup>1</sup> | Yes | Yes | Yes / Yes<sup>2</sup> | Yes<sup>3</sup> | Yes / Yes<sup>4</sup> |
| MACE-ER-T1 | Yes | Yes | Yes<sup>1</sup> | Yes | Yes<sup>5</sup> | Yes / Yes<sup>2</sup> | Yes<sup>3</sup> | Yes / Yes<sup>4</sup> |
| DPA4C-ER | Yes<sup>6</sup> | No | No | Yes<sup>7</sup> | Yes | Yes / No<sup>8</sup> | Yes<sup>9</sup> | Yes<sup>10</sup> / Yes |

<sup>1</sup> Exactly two periodic axes; the occupied slab must be contiguous and its empty normal gap must exceed the cutoff plus skin. Slab stress and wires are refused ([slab boundaries](advanced-usage.md#slab-boundaries-and-the-ase-calculator)).<br>
<sup>2</sup> Fully periodic cells only; refused for isolated and slab boundaries and together with an electric field. NPT, NPH and cell relaxation are CLI modes ([periodic virial and cell dynamics](npt-virial.md)).<br>
<sup>3</sup> Uniform field; adds pair-response field forces while reported energies remain field-free.<br>
<sup>4</sup> Mixed is the default; MACE also accepts experimental `fp32`.<br>
<sup>5</sup> The Z*(pair) method follows the architecture: one-hop for MACE-ER-T1 and DPA4C-ER, multi-hop for MACE-ER-T2.<br>
<sup>6</sup> Fully periodic, right-handed, fixed cell.<br>
<sup>7</sup> Requires `dpa4c.execution: reference` ([multi-GPU execution](dpa4c-er.md#multi-gpu-execution)).<br>
<sup>8</sup> Fixed-cell virial/stress only; NPT, NPH and cell relaxation are refused.<br>
<sup>9</sup> Single GPU; refused on multi-GPU and together with stress.<br>
<sup>10</sup> Requires `execution: reference` and `compress: false`.

## Requirements

- Python 3.12 and PyTorch 2.11.0; the package pins Triton 3.6.0 and Warp 1.17.0.
- NVIDIA CUDA GPUs for the execution workflows described here. Backend build profiles include NVIDIA B200 (`sm_100`) and RTX 5090 (`sm_120`); their DPA4C native builds require CUDA `nvcc` 12.8 or later and a CUDA major version matching PyTorch. A profile alone does not establish numerical qualification for every model or option.
- MACE: `mace-torch==0.3.15`, `e3nn==0.4.4`, Toolkit-Ops 0.5.0, and the pinned `mace-er` source below.
- DPA4C: DeepMD-kit 3.2.0, the DPA4C-ER plugin (`deepmd-lr` 0.1.0) from `plugins/deepmd-lr`, `e3nn==0.6.0`, and Toolkit-Ops 0.5.0.

Use separate environments for MACE and DPA4C: their dependency pins conflict. The [dependency profiles](../configs/dpa4c/README.md) describe this separation.

## Installation

The MACE-ER stack installs from PyPI; the pinned `mace-er` source is not on PyPI, so install it first:

```bash
python -m pip install 'git+https://github.com/AM3GroupHub/mace-er.git@d0403b1c7e2b416d946c7e5922b0272069f930ff'
python -m pip install 'erstream[mace,cueq,cueq-cu13]==0.1.2'
```

From a source checkout, replace the second command with `python -m pip install '.[mace,cueq,cueq-cu13]'`. DPA4C-ER requires a source checkout: the `deepmd-lr` plugin is not on PyPI, and the constraints and native operator sources ship with the repository ([DPA4C-ER installation](dpa4c-er.md#installation)). The test suite also runs from a checkout ([Testing](#testing)).

## Configuration reference

Unless marked otherwise, options below belong to Python `build_evaluator` arguments or the YAML `evaluator` mapping and describe MACE defaults. Unknown YAML keys are rejected. DPA4C defaults and restrictions are separate.

| Option | Default and behavior |
|---|---|
| `model_family` | `auto`; explicit `mace` or `dpa4c` selects a backend. |
| `devices` | MACE: `all` visible CUDA devices; integer selects the first N, list selects devices. DPA4C defaults to `[0]`; use an explicit list/count and `dpa4c.execution: reference` for multiple GPUs. |
| `precision` | `mixed`; `fp64` selects the FP64 reference policy. Experimental MACE-only `fp32` also lowers network readouts to FP32 while geometry and long-range electrostatics remain FP64. |
| `tiles` / `planner` | `0` / `auto`: automatic grid/resource selection, potentially including GPU probes. Explicit `tiles=K` selects a cubic grid; planner also accepts `model` and `probe`. |
| `tile_shape` / `owners_per_tile` | `grid` / `None`. Periodic MACE tiles can instead be equal-count `morton` or `rcb` (recursive coordinate bisection) partitions, sized by `owners_per_tile` (planner when `None`); results equal `grid` to round-off. See [advanced usage](advanced-usage.md). |
| `skin` | MACE: 2.0 angstrom; DPA4C: 0.5 angstrom. |
| `response` | `auto`; selects recomputation or retained graphs under planner admission. `recompute` repeats local forwards; `retain` preserves pass-1 graphs. |
| `pair_schedule` | Z*(pair) method. `auto` (default) takes the model architecture's method, resolved once and used by every execution mode (stored and streamed topology, every multi-GPU rank, the memory probe and the FP64 gate): `one_hop` for receiver-local one-hop models (MACE-ER-T1; declared and recomputed `receptive_hops == 1`), `multi_hop` otherwise (MACE-ER-T2, engines whose receiver locality is not established). The plan records `zstar_method` and `zstar_method_reason` (`pair_schedule`/`pair_schedule_reason` carry the same values). Explicit `one_hop` on a multi-hop model raises; explicit `multi_hop` runs on any model. A mode or option that cannot run the resolved method raises instead of switching method. DPA4C-ER always runs the one-hop method (strictly local descriptor; recorded in its plan). |
| `kernels` | `None` (YAML `null`): mixed MACE models use signature-bound defaults when eligible: `radial` (FP64 quintic Hermite tables of each layer's radial basis and MLP over [0.125 angstrom, cutoff], evaluated in double-single FP32 on CUDA) for runs whose resolved Z*(pair) method is `one_hop` (MACE-ER-T1), and `compiled_epilogues` for two-interaction models (MACE-ER-T2). `multi_hop` runs keep the native radial MLP by default (no measured speed gain); request `radial` explicitly to use tables there. Each radial table is checked at load against the exact FP64 radial MLP (values and radial derivatives at four interior points per interval); it applies only if both errors stay below `1e-8` of the layer's largest magnitude, below the FP32 rounding of the native MLP. The plan records `kernels`, `kernels_config`, `kernels_defaulted`, `kernels_default_reason` and `kernels_default` (per-kernel decision and the table's `radial_accuracy_check`). A failed check or an ineligible model keeps the native radial MLP with the reason recorded. Radii below 0.125 angstrom are refused, never extrapolated. Set `{}` or `'none'` to disable. FP64 (the reference) and experimental FP32 receive no defaults; explicit mappings are never augmented. |
| Symmetric U | Six strain lanes for rotation-invariant MACE raw charges on the general response path, including compiled epilogues. Set `ERS_BORN_SYMMETRIC_U=0` **before importing ERStream** to restore nine independent lanes. Analytic/native tangent schedules retain their own nine-lane lowering. |
| `compute_born` | `false`; `true` requests Z*(pair) every evaluator call. A field also requests it. |
| `run.born_every` | `0` (disabled); positive M requests Z*(pair) every M MD steps. MACE requires explicit tiles when enabling this cadence without `compute_born`. |
| `compute_virial` | `false`; enables periodic virial/stress. Refused for isolated/slab boundaries and electric fields. DPA4C cells remain fixed. |
| `charge_sign` | `auto`: choose the reporting sign from the first projected charges for eligible neutral, multi-element systems; otherwise +1. Numeric `1` and `-1` override. Field-free energies/forces retain native arithmetic. |
| `efield` | `None`; finite `[Ex, Ey, Ez]` in eV/angstrom/e. Adds pair-response field forces; reported energies remain field-free. Field stress and DPA4C multi-GPU fields are unsupported. |
| Total charge | YAML top-level `total_charge`, or Python `atoms.info['total_charge']` (alias `charge`); default 0. DPA4C `charge_spin` defaults to `[Q, 1]`; explicit Q must agree with the structure. |
| Boundaries | Input `atoms.pbc` (YAML top-level `pbc` override): all true selects SPME; all false selects isolated MACE electrostatics. Two periodic axes use the restricted MACE slab path; wires are refused. DPA4C requires all true. |
| `mesh_policy` / `mesh_spacing` / `spline_order` | MACE periodic: `auto` / `None` / `6`. `auto` resolves the checkpoint's own PME mesh for the cell (mace-er d0403b1 rule, as the mace-er calculator: trained `mesh_spacing`, else per axis `max(trained mesh_dimensions, ceil(2 alpha L))`, else spacing `min(1 A, 1/(2 alpha))`), rounded up to 7-smooth sizes. An explicit `mesh_spacing` (e.g. `60/144`, the 0.1 default) selects a fixed spacing; `{'reference_cell': h0}` scales the mesh trained for cell `h0`. Slabs keep `60/144` unless given. The resolved policy is in `ev.plan['mesh_policy']`. |
| `execution_schedule` | `auto`: `compact` when every condition holds (MACE long-range model, fully periodic cell, one device, no electric field, unfiltered charges, mixed or FP64 precision, no CUDA graphs, no term reporting), else `general`. Compact evaluates the SPME energy, forces, dE/dq and virial from the half spectrum in one pass (virial before the inverse FFT) and writes forces and Z*(pair) into donated output storage: energy, forces, charges and Z*(pair) are identical to `general`, the virial agrees to FP64 round-off. The PME mesh is fixed for a run under every `mesh_policy`, as compact requires. The plan records `execution_schedule`, `requested_execution_schedule` and `execution_schedule_reason`. Explicit `general` or `compact` are kept (compact refuses unsupported boundaries, fields and devices). |
| `topology` | `stored`: every tile's rc+skin halo graph stays on the device between steps. `stream` (single device, either execution schedule and Z*(pair) method): only owner partitions persist and each tile is rebuilt per pass at the exact cutoff; about 0.3 kB/atom instead of 2-2.7 kB/atom resident on water. |
| `pme_chunk_bytes` | `None` (2 GiB, or `LEAN_PME_CHUNK_GIB`); bounds the single-device periodic PME temporaries per chunk under both execution schedules (the FP64 mesh buffer itself is unaffected). |
| `objective` | `latency`; `throughput` for several devices; `capacity` ranks candidates by estimated peak memory (smallest first). |
| `solver_kwargs` | MACE isolated `method: auto`: exact sums for N ≤ 200,000; split free-space FFT above. `exact` and `split` override. |
| `report_terms` | `false`; optional energy decomposition. See backend restrictions in the API/source. |

Default kernels require no CUDA graphs and no force-term reporting; incompatible requests keep the native modules and record `kernels_default_reason`. Explicit kernel requests retain their admission checks. `radial` and `compiled_epilogues` permit automatic tiles; other kernels require explicit tiles.

For DPA4C, `dpa4c.execution` defaults to `optimized`, `dpa4c.compress` to `0.01`, and `dpa4c.node_tile` to `32768`. Optimized execution requires native artifacts and a hardware profile. Select `execution: reference` explicitly for the plugin reference path; uncompressed reference execution uses `compress: false`. All `dpa4c` options are listed in the [DPA4C-ER guide](dpa4c-er.md#configuration).

## Precision and accuracy

For MACE, `mixed` uses an FP32 network backbone with FP64 geometry, protected energy/charge readouts, root state, long-range electrostatics, and response accumulation. The loader enforces this policy independently of checkpoint storage dtype. DPA4C `mixed` uses its backend's loaded precision and compression policy; it does not apply the MACE precision transform. DPA4C `fp64` rebuilds the whole network (descriptor, fitting, charge head) in FP64 and requires `execution: reference` with `compress: false`.

Numerical tests compare tiled evaluation with whole-system FP64 evaluation, single- with multi-GPU results, and repeated mixed with FP64 results. Pair-response tests compare mixed with FP64; CPU tests also check precision invariants. These are numerical implementation checks, not independent physical validation of BECs. Validate the chosen checkpoint, structure, boundary, and requested outputs against FP64 for the intended use; mixed energy offsets and tolerances are model dependent.

## Testing

Install the MACE-ER stack with the test dependencies and run CPU tests:

```bash
python -m pip install 'git+https://github.com/AM3GroupHub/mace-er.git@d0403b1c7e2b416d946c7e5922b0272069f930ff'
python -m pip install '.[mace,dev]'
CUDA_VISIBLE_DEVICES= PYTHONPATH=src python -m pytest -q tests -m 'not gpu and not multi_gpu'
```

GPU tests are opt-in via the `gpu` marker; `multi_gpu` marks tests requiring at least two devices. For MACE gates with a small trusted checkpoint and structure:

```bash
PYTHONPATH=src python -m pytest tests/test_gpu.py -m gpu --model model.model --structure small.extxyz
```

Missing CUDA or required inputs cause these gates to skip. DPA4C has separate artifact/reference gate inputs described in the [DPA4C-ER guide](dpa4c-er.md#validation-and-gpu-gates). Report skipped tests separately from passes.
