# DPA4C-ER

DPA4C-ER models run through the DeePMD-kit model plugin bundled in [plugins/dpa4c-er](../plugins/dpa4c-er)
(import package `deepmd_lr`). This page covers installation, native builds, configuration, outputs, multi-GPU
execution and the GPU gates. General options are in the [user guide](user-guide.md).

## Installation

Use a separate Python 3.12 environment; the DPA4C and MACE dependency pins conflict. From the repository root:

```bash
python -m pip install -c configs/dpa4c/constraints/toolkit-ops-041.txt '.[dpa4c]' ./plugins/dpa4c-er
```

Install the plugin from that path in the same resolver transaction. ERStream verifies the installed plugin against
the per-file SHA-256 recorded in `src/erstream/backends/dpa4c/source-manifest.json` before loading a model and
refuses a plugin whose source differs. The [dependency profiles](../configs/dpa4c/README.md) describe the pins.
Checkpoints are external; only load trusted checkpoints.

## Native builds

The optimized single-GPU path uses CUDA operators shipped as source in `native/dpa4c/{sto,water}/{candidate,readout}`.
No compiled library is distributed. Build them for the target GPU before selecting `execution: optimized`.

1. Generate the verified source resources (once per checkout; wheels contain them already):

   ```bash
   python tools/dpa4c/sync_resources.py           # writes src/erstream/backends/dpa4c/_resources
   python tools/dpa4c/sync_resources.py --check   # verify an existing tree
   ```

2. Record the toolchain and prepare a build. Preparation never invokes a compiler or probes a GPU:

   ```bash
   python -c 'import json; from erstream.backends.dpa4c.build import inspect_toolchain; print(json.dumps(inspect_toolchain(), indent=2))' > toolchain.json
   python tools/dpa4c/build_native.py --family sto --role candidate --profile b200 --prepare-only --toolchain-json toolchain.json
   ```

3. Compile with `--execute` instead of `--prepare-only`. The builder compiles the staged sources with recorded
   commands, inspects the library with `cuobjdump`, and writes a receipt with the library, log and tool hashes.

Build every group the model uses (`--family sto|water`, `--role candidate|readout`). The water candidate also
builds a 65536-node tile variant with `--node-tile 65536`. Outputs live under `$ERS_CACHE_DIR/dpa4c/<build-key>/`;
the key covers every source byte, the profile, flags, PyTorch ABI and compiler identities, so a changed source or
toolchain produces a new build and existing keys are never overwritten.

| Profile | Target | Compiler requirement |
|---|---|---|
| `v100` | sm_70 | CUDA 12 |
| `h100` | sm_90 | `nvcc` CUDA major matching PyTorch |
| `rtx5090` | sm_120 | `nvcc` 12.8 or later |
| `b200` | sm_100 | `nvcc` 12.8 or later |

Loading verifies the actual GPU architecture, the library hash and the compiled tile limit and registration
namespace before any numerical dispatch. `python -m erstream.backends.dpa4c.deepmd_build --archive source.tar.gz
--profile b200 --cache build-cache` prepares (and with `--execute` builds) a DeePMD-kit 3.2.0 wheel from a
verified source archive without installing it.

## Configuration

Select the backend with `model_family: dpa4c` (or `auto`, which recognizes a DPA4C checkpoint from its
structure). Backend options live in the nested `dpa4c` mapping; unknown keys are refused, and MACE-only options
(tiles, pair schedules, `kernels`, planner overrides, `cueq`) are refused.

| Option | Default and behavior |
|---|---|
| `execution` | `optimized`: compiled single-GPU pipeline; requires `native_artifact` receipts and `hardware_profile`. `reference`: the plugin's evaluator, required for multi-GPU, FP64 and tiled reference runs. |
| `native_artifact` | Mapping `candidate`/`readout` to freshly built receipt directories. |
| `workspace` | Directory receiving the verified sources used by the optimized pipeline. |
| `hardware_profile` | `v100`, `h100`, `rtx5090` or `b200`; must match the native build. |
| `compress` | `0.01`; DeePMD descriptor compression. `false` uses the uncompressed graph (required for FP64). |
| `node_tile` | `32768`; descriptor and paired-reverse node tile, `32768` or `65536` (water candidate only). |
| `fitting_subtile` | `16384`; fitting-network subtile, at most `node_tile`. |
| `cell_bin_profile` | `None`; `b200` or `rtx5090` selects ERStream's cell-list ceiling of 33554432 cells. |
| `cell_list_max_nbins` | `None` (the ceiling above); an explicit cap must agree with `cell_bin_profile`. A cap below the natural grid coarsens the cell list (8x more candidate pairs per halving); receipts record `coarsened`. |
| `cell_counter_budget_bytes` | `None`; optional bound on the two int32 cell-counter arrays, checked before allocation. |
| `toolkit_ops` | `0.4.1`; the supported Toolkit-Ops profile. `0.5.0` is not supported for DPA4C execution. |
| `charge_spin` | `[Q, 1]`, with Q from the structure's total charge; an explicit Q must agree with it. |
| `reference_tile_atoms` | `None`; with `execution: reference`, `compress: false` and one GPU, evaluates the reference in sequential spatial tiles (one tile plus O(N) outputs and the PME mesh in memory, at the cost of a second forward). |
| `multi_gpu` | `false`; `true` selects spatial ranks also for one device. Several explicit `devices` select spatial ranks automatically. |
| `rank_timeout_s` | Integer deadline for rank responses, 1 to 900 s. |
| `checkpoint_sha256` | Optional assertion of the checkpoint hash. |
| `md_timestep_fs` | Optional assertion of the MD time step bound into the runtime key. |

`reference_config(profile)` in `erstream.backends.dpa4c.config` returns the tile and cell-bin settings of the
reference recipe for `b200` or `rtx5090`. Hardware names never select a model
family or a native source variant; the 65536-node water tile must be requested explicitly.

`precision: mixed` uses the backend's loaded precision and compression policy. `precision: fp64` rebuilds the
whole network (descriptor, fitting and charge head) in FP64 and requires `execution: reference` and
`compress: false`. FP32 is refused.

### Supported scope

Fully periodic, right-handed, fixed cells; NVE, NVT and fixed-cell minimization. Slab and open boundaries,
NPT/NPH and cell relaxation, charge filters, Hessian-vector products and changing cells are refused. A uniform
external field is supported on one GPU, not together with stress. The total charge can change at run time only in
uncompressed reference sessions. DPA4C-ER always uses the one-hop Z*(pair) method (its descriptor is strictly
local), recorded in the plan.

## Outputs and units

The evaluator returns energy in eV and forces in eV/angstrom; `forces` is a stable device buffer that callers must
clone to retain. Result maps hold `force`, `raw_charge` (before total-charge projection), `charge` (projected and
multiplied by `sqrt(eps_inf)`, in e), `dE_dq`, and on request `born`/`born_charge` (N x 3 x 3 in e, all nine
components, scaled by the same factor). Energies and forces are not rescaled. The virial is in eV and the stress is
`-virial/volume`; ASE exposes six stress components and Born charges flattened to N x 9. Per-atom energy terms are
kept only with `report_terms` (reference execution); optimized execution refuses force splitting.

## Multi-GPU execution

Spatial ranks evaluate one structure on several GPUs of one node with `execution: reference`:

```yaml
evaluator:
  model_family: dpa4c
  devices: [0, 1, 2, 3]
  precision: fp64
  compute_born: true
  compute_virial: true
  dpa4c:
    execution: reference
    compress: false
    rank_timeout_s: 120
```

Each rank owns a spatial block of atoms plus a one-cutoff halo and evaluates the local network for its owned
centres. Rank 0 applies the total-charge projection and solves the global PME problem once; the charge cotangent is
broadcast back for the local reverse passes, and forces, virial and all nine Z*(pair) components are assembled by
global atom index. Decomposition changes only the summation order. Devices must be distinct, explicit CUDA
ordinals (`devices: all` is refused). With positive `compress` each rank uses the compressed native operators; with
`compress: false` it uses the uncompressed graph. Optimized execution, distributed PME, fields, slab/open
boundaries and changing cells are refused on this path. Memory does not scale as 1/W: rank 0 holds the full PME
mesh and positions are replicated per rank.

## Validation and GPU gates

Optimized single-GPU DPA4C-ER execution has not yet been retested on GPUs in this release; compare it with the FP64 reference before production use.
Other GPU architectures and multi-GPU DPA4C-ER execution have not yet been validated against this reference.

- `erstream gate config.yaml --devices 1` compares explicit reference and optimized results with the bounds
  E/N 1e-5 eV/atom, F 1e-4 eV/angstrom, stress 1e-5 eV/angstrom^3, q 1e-4 e and Z*(pair) 1e-5 e.

The command requires trusted inputs and freshly built native artifacts, and never falls back to another path. See `examples/dpa4c/fixed-cell.yaml` for a complete optimized configuration.
