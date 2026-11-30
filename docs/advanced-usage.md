# Advanced usage and detailed reference

Detailed options, restrictions and validation interfaces that do not belong in the [README](../README.md) or the [user guide](user-guide.md). Where this page differs from them or from the source, the README, the user guide and the source take precedence.

## DPA4C field and charge

DPA4C-ER accepts a uniform `efield: [Ex, Ey, Ez]` in eV/Angstrom/e
(equivalently V/Angstrom). It requests all nine pair-Born components, applies
`charge_sign` first, then adds `field_force = Z_screened.T @ E` to the stable
force buffer. The plugin already scales `Z_screened` by `sqrt(eps_inf)`;
ERStream applies no second screening factor. As in MACE-ER and the DPA4C-ER plugin,
this is a force response: reported energies remain field-free, with no
polarization-energy or electric-enthalpy term. Field virial/stress is refused.
A missing or invalid pair-Born response is an error.

For an uncompressed reference session, assign `ev.total_charge = Q` at runtime,
or update ASE `atoms.info['total_charge']` (alias: `charge`). Changes invalidate
cached results and re-decide `charge_sign`, without reconstructing the evaluator.
Both aliases must agree if supplied. An explicit `dpa4c.charge_spin[0]` must
agree with the initial atoms charge; otherwise the initial charge comes from
`atoms.info` (default zero), with multiplicity one. Multiplicity stays fixed.
Reported charges retain the plugin's `sqrt(eps_inf)` screening convention;
the unscreened projected charges sum to Q.

```yaml
total_charge: 0.0
evaluator:
  model_family: dpa4c
  efield: [0.0, 0.0, 0.01]
  dpa4c:
    execution: reference
    compress: false
```

Compressed tables bake in `charge_spin`; optimized sessions also pin it in the
runtime identity. Changing Q in either session is refused with a reason and
requires a new evaluator. Default compression and optimized execution are
unchanged. Plans record the initial field/condition; execution receipts and
snapshots record the current field, Q, energy convention and reporting sign.
CPU tests cover this path; it has not yet been validated on GPUs.

## Performance options

`build_evaluator` and the YAML `evaluator` mapping accept the options below. Defaults keep the general
implementations; every opt-in keeps its own model, topology, precision, device and lifetime guards, and a
combination it cannot run raises instead of falling back. Unless stated
otherwise, the options are tested on CPUs and have not yet been validated together on GPUs.

| Option | Values (default first) | Notes |
|---|---|---|
| `pair_schedule` | `auto`, `one_hop`, `multi_hop` | `auto` takes the model architecture's Z*(pair) method (see the [user guide](user-guide.md)). `one_hop` is GPU-qualified on RTX 5090 for MACE-ER-T1. |
| `kernels` | `None`, mapping of `radial`, `indexed`, `segment_sum`, `compiled_epilogues` | `None` gives one-hop runs (MACE-ER-T1) `radial` tables and eligible mixed MACE-ER-T2 `compiled_epilogues`; `{}` or `'none'` disables them. `indexed` and `segment_sum` need explicit `tiles` or `owners_per_tile`. `radial` + `indexed` with `one_hop` is the recorded fast MACE-ER-T1 configuration on B200. |
| `execution_schedule` | `auto`, `general`, `compact` | `auto` selects compact (single-pass SPME spectrum, early virial, donated outputs) on one device with fully periodic cells, no field and unfiltered charges, else general; the reason is in `ev.plan['execution_schedule_reason']`. Outputs are identical; the virial agrees to FP64 round-off. |
| `planner` | `auto`, `model`, `probe` | `auto` reuses a validated cached choice or times the feasible grids; `model` uses the memory model only; `probe` times the grids without the cache. |
| `cuda_graphs` | `False`, `True` | Experimental, small systems only (graph pools grow with system size). |
| `ERS_T2_LAUNCHES` | `0`, `1` | Environment switch for packed MACE-ER-T2 strain launches. |

`cuda_graphs=None` reads `ERS_CUDA_GRAPHS`; an explicit value overrides it. Unknown options raise an error.

## Quick start

Supply your checkpoint and structure, then edit the relative paths in a configuration:

```bash
erstream plan examples/protein-in-water.yaml
erstream run examples/protein-in-water.yaml
# Set run.resume: true and increase run.steps to continue the same MD checkpoint.
erstream gate examples/protein-in-water.yaml --devices 2
```

`plan` loads the model and builds candidate tile topology; it does not execute model forwards. It needs a CUDA device
for the memory query. `run` uses the same evaluator for every input. All-periodic `atoms.pbc` selects PME;
all-open selects exact isolated sums up to 200,000 atoms, split free-space FFT above. Exactly two periodic axes select the slab path described below; one periodic axis (wires) is refused. `gate` compares FP64 energy, forces and charges
on one versus N devices, exits nonzero on failure, and optionally compares Z*(pair) with `--born`.

```python
from erstream import build_evaluator
from mace_er.nvalchemi.md import VelocityVerlet
from ase import units

if __name__ == "__main__":
    ev = build_evaluator("model.model", atoms, devices="all")
    try:
        md = VelocityVerlet(ev, atoms, 1.0 * units.fs)
        try:
            md.run(1000)
        finally:
            md.close()
    finally:
        ev.close()
```

Scripts using `devices>1` must put evaluator construction and execution inside the
`if __name__ == "__main__":` guard. Workers use multiprocessing spawn. A recursive call during
spawn bootstrap raises an explicit guard error.

ASE workflows can use `erstream.ase.ERStreamCalculator` (see [Slab boundaries and the ASE
calculator](#slab-boundaries-and-the-ase-calculator)). Use the native CLI loop for production MD speed.

Compiler caches are set only when their environment variables are unset: `TRITON_CACHE_DIR` and
`TORCHINDUCTOR_CACHE_DIR` use per-user subdirectories of `ERS_CACHE_DIR` (default `~/.cache/erstream`).
Set that root to a writable, executable filesystem on the compute node before starting Python.

## Defaults and supported settings

Combinations of options are tested on CPUs unless the [performance options](#performance-options)
state otherwise.

| Setting | Default and behavior |
|---|---|
| Devices | `all`: one worker per visible CUDA device; a positive integer means the first N; a list selects device indices or strings |
| Precision | `mixed` (default and benchmark baseline): FP32 backbone, FP64 readouts/root state; `fp64`: FP64 model; `fp32` (EXPERIMENTAL, MACE only): entire neural network including energy/charge heads, offsets and scale-shift in FP32; geometry/cell, charge projection, PME/free-space electrostatics and global reductions stay FP64. This is not end-to-end FP32. |
| Tiles | `0`: try cubic K=2 through 8 on the actual structure; choose the first plan below 80% of device memory; a positive integer overrides K |
| Memory estimate | Checkpoint calibration probe on the target GPU (three tile sizes): measured per-node and per-edge tile workspace times 1.35, measured resident bytes, stored or streamed topology, plus the lean PME peak (mesh buffer + chunk temporaries from the actual chunk shapes). Empirical, not an OOM guarantee across models/devices; probes on large tiles remain the admission check |
| Skin | 2.0 A; rebuild after maximum displacement exceeds skin/2 |
| Shape buckets | on: each depth group pads nodes to 1024 and edges to 16384; unrolled periodic Born graphs stay unpadded; models declaring non-inert padding use unpadded graphs |
| Pruning | on when applicable; self-check owner values and gradients against stock forward, fall back if unsupported or outside tolerance |
| Tile split | periodic multi-GPU: grid tiles are dealt in snake order by descending owned-atom count, equal-count `morton`/`rcb` tiles in strided order; isolated: spatial split |
| Execution schedule | `execution_schedule: auto`: compact SPME spectrum, early virial and donated outputs on one device with fully periodic cells (no field, unfiltered charges); general otherwise, with the reason in `ev.plan['execution_schedule_reason']`. Identical energy, forces, charges and Z*(pair); virial to FP64 round-off |
| Radial tables | mixed MACE: `kernels: null` selects checkpoint-built FP64 radial tables for one-hop Z*(pair) runs (MACE-ER-T1; checked at load against the exact radial MLP, tolerance `1e-8` relative) and compiled epilogues for MACE-ER-T2; `kernels: none` keeps the native modules |
| Periodic PME | FP64 lean storage on one GPU; slab-decomposed distributed PME and NCCL on several; order 6; default mesh = the checkpoint's resolved mesh (`mesh_policy: auto`, see the README table), rounded up to 7-smooth dimensions; `mesh_spacing` selects a fixed spacing; `pme_chunk_bytes` bounds temporaries |
| Tile topology | `topology: stored` keeps all tile graphs; `stream` rebuilds each tile per pass from a per-call cell list at the exact cutoff (owner outputs agree with stored topology to round-off) |
| Tile shape | `tile_shape: grid` (default) splits periodic cells into `kx x ky x kz` boxes sized by `tiles`. `morton` (Z-order chunks) and `rcb` (recursive coordinate bisection into boxes) cut fully periodic cells into tiles of equal owner count, sized by `owners_per_tile`: omit it to let the planner choose, or set it to a value recorded for your GPU and model. Outputs equal `grid` to round-off; single- and multi-GPU, stored and streamed topology. Slab and open boundaries use `grid`. |
| Response mode | `recompute`: two forwards; `retain` keeps pass-1 graphs on multi-GPU workers and requires explicit tiles; one-device retain is refused |
| Charge sign | `charge_sign: auto` (Python/ASE/YAML): decide once from the first projected charge mean of the most electronegative element present, using the pinned mace-er Pauling table; flip if positive. Only neutral, multi-element long-range systems qualify; otherwise +1. Explicit numeric `1`/`-1` overrides. Applies to raw/reported charges, dE/dq and all nine pair/Born components before field forces; energy and field-free forces retain native arithmetic. MACE and DPA4C use the same rule. |
| Term outputs | `report_terms: false` (Python/ASE/YAML; CLI `--report-terms`): opt in to `energy_short_range`, `energy_long_range`, `atom_energy_short_range`, `atom_energy_long_range`, `atom_energy`; ASE aliases `energies`/`node_energy` (total) and `node_lr_energy`. All atom arrays use caller order, including rank assembly. No extra solve or backward; disabled preserves the existing execution path. Existing native scalar term keys remain available when disabled. |
| Force terms | `report_force_terms: false` requires `report_terms: true` (CLI `--report-force-terms` implies both). MACE single-device general eager execution adds **one tiled forward and SR backward per call**, retaining one tile at a time. `force_short_range` + `force_charge_response` + `force_long_range` = total force; the latter is the direct electrostatic force, as in mace-er. `force_lr_total` = charge response + direct LR, so SR + LR total = total force. SR-only models split for free. Multi-GPU, fields, CUDA graphs and optional `kernels` refuse this separate flag (it suppresses default kernels and keeps the general execution schedule). |
| Reporting scope | Energy reporting supports MACE periodic, slab, isolated and multi-GPU paths. Compact execution refuses because it discards per-atom LR storage. DPA4C reference execution exposes existing per-atom energies; optimized execution refuses because its boundary omits them. DPA force splitting refuses. CLI MD writes `terms-STEP.npz` beside each configured trajectory frame (`frame_every`); evaluator and ASE expose results after each call. |
| Z* | off; `compute_born: true` every call or `born_every: M` every M MD steps computes the pair-response tensor; an external field also requests it |
| Boundaries/cell | periodic virial/stress, NVE, NVT (Langevin/NHC), MTK NPT/NPH, FIRE2 cell relaxation; [conventions and tests](npt-virial.md) |
| Open solver | `method: auto`: exact at N <= 200,000, split FFT above; override with `exact` or `split`; checkpoint alpha in 0.1-2.0 inverse angstrom (see below) |

Recorded tile sizes are passed explicitly; the code never looks them up from the GPU or the checkpoint.
Example values measured on one RTX 5090 (32 GB) for water, mixed precision, Z*(pair) every step, stored
topology (planner choices at 3-4M atoms): MACE-ER-T2 about 12,000-14,000 owners per tile, MACE-ER-T1 about
14,000-20,000.

```yaml
evaluator:
  tile_shape: morton      # or rcb; grid (default) uses tiles instead
  owners_per_tile: 13000  # recorded for this GPU and model; omit to let the planner choose
```

Mixed precision retains a known absolute energy offset versus FP64 (about 2.4e-5 eV/atom for the
model it was measured on). That is not a bound for other checkpoints. Use FP64 and validate the model and system
when absolute energies matter. Z*(pair) is a model response output; internal numerical agreement is not independent
physical validation of periodic polarization.

## Configuration

Paths are relative to the YAML file. Unknown top-level, evaluator and run keys are rejected.

| Section | Keys |
|---|---|
| Top level | required `model`, `input`; optional `output` (default `run`), `pbc`, `total_charge`, `diagnostics` (true) |
| `evaluator` | `devices`, `precision`, `tiles`, `skin`, `cueq` (true), `head` (model default), `response`, `report_terms`, `report_force_terms`, `compute_born`, `efield` (three components), `eps_inf` (1), `mesh_policy` (auto), `mesh_spacing`, `pme_chunk_bytes`, `topology` (stored), `execution_schedule` (auto), `kernels` (null), `tile_shape` (grid), `owners_per_tile`, `objective`, `spline_order`, `solver_kwargs` |
| `run` | `mode` (`minimize`, `nve`, `nvt`; default nvt), `steps` (total target; default 1000 MD/2000 minimize), `dt_fs` (1), `temperature_K` (300), `seed` (17), `thermostat` (`langevin` or `nhc`), `friction_fs` (0.01), `tau_fs` (100), `fmax` (0.5), `log_every` (500 MD/50 minimize), `frame_every` (0), `checkpoint_every` (20000), `resume` (false), `born_every` (0), `max_temperature` (2000 K) |

`input` accepts ASE structures or NPZ with `numbers`, `positions`, `cell`, optional `total_charge`, and explicit `pbc`
in the file or YAML. Optional NPZ `solute_indices`, `atom_names`, `residue_ids` enable neighbour-list bond stretch,
hydrogen-bond count, backbone RMSD and radius of gyration. No system-sized pair distance matrix is constructed.
The checkpoint's enabled head determines the supported elements; no system-name or checkpoint-specific path exists.
Open `solver_kwargs` accept `method` (`auto`, `exact`, `split`), `exact_threshold` (200000),
`exact_chunk` (128 receiver atoms), `exact_backend` (`auto`, `torch`, `triton`), plus all `FreeSpaceFFT`
options (beta 0.25, spacing 1 A, cutoff 12 A, margin 10 A, Triton near backend). The automatic threshold
is a conservative policy, not a measured B200 crossover. `ev.plan` and results record `isolated_method`.
On several GPUs the split solver partitions receivers across persistent ranks.

Outputs: `plan.json`; `thermo.jsonl` with energies, temperature, `s_per_step`, cumulative `rebuilds` and optional solute
diagnostics; optional `frame-STEP.extxyz`, `born-STEP.npy`; and mace-er `state.ckpt.npz`. MD resume restores integrator
state, including thermostat noise. Rows and frames beyond the checkpoint are removed before appending. SIGINT,
SIGTERM and SIGUSR1 request a stop at a step boundary and save the checkpoint. FIRE2 writes `minimized.extxyz` and
`minimize.log`; exact minimizer resume is unavailable in the pinned API, so restart from a saved structure instead.

## Validation

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=src python -m pytest -q tests -m 'not gpu'
python -m ruff check src tests tools
# Opt-in on a GPU host, with a small trusted checkpoint and structure:
PYTHONPATH=src python -m pytest tests -m gpu --model model.model --structure small.extxyz
```

CPU coverage includes exact topology/halos, bucket invariants, balanced assignment, slab PME simulation versus lean
PME, charge projection/filtering versus mace-er, free-space FFT versus direct summation, a synthetic two-layer
MACE-ER whole-graph comparison, compatibility loading, planner/configuration and evaluator/integrator interfaces.
GPU gates cover tiled versus whole graph, 1 versus N devices, and mixed versus FP64 with explicit tolerances.
The plan and result metadata record `charge_sign_setting` and resolved `charge_sign`
(`null` before an automatic decision). Multi-GPU selection uses the globally assembled
charge vector on rank 0 and publishes one scalar to all workers once. Subsequent
steps use a Python float and skip response multiplies for +1.

Select with `build_evaluator(..., precision="fp32")`, `ERStreamCalculator(..., precision="fp32")`,
or YAML `evaluator: {precision: fp32}`. Receipts retain `precision_policy`; FP32 currently
requires the general execution schedule; it rejects MACE `kernels` and DPA4C
explicitly. It has not yet been validated on GPUs.

### Free-space alpha and accuracy references

Open-boundary MACE-ER evaluation uses the checkpoint alpha at runtime. The
supported interval is **0.1 <= alpha <= 2.0 inverse angstrom**, finite; this is
an implementation support interval, not a physical restriction on training.
The term rejects values outside it before allocation. Alpha remains a model
parameter: changing a trained checkpoint's alpha changes its Hamiltonian.

For `s = alpha / 0.6`, default `beta = 0.25*s`, near cutoff `12/s` angstrom,
and margin `10/s` angstrom preserve beta/alpha and beta*cutoff = 3.0.
Default mesh spacing is `1/s` angstrom at alpha=0.6 (the original arithmetic),
and `0.5/s` angstrom at other alphas for a more conservative interpolation
error budget. Thus the near C2 tail remains in the same dimensionless interval
and beta*spacing is 0.25 (legacy) or 0.125 (refined). The sampled convolution
spectrum and cloud-self table are generated from beta and spacing when planning;
there are no fixed-alpha table files. Explicit beta/spacing/cutoff/margin
arguments retain physical units and override these defaults; their accuracy must
be checked separately. Restarts record alpha and reject an incompatible mesh;
old checkpoints without alpha are interpreted as alpha=0.6.

Under a geometrically similar rescaling, potential/energy errors scale as
alpha and force errors as alpha squared at fixed dimensionless discretisation.
This is not a universal absolute error bound for arbitrary charges/geometries.
The CPU FP64 regression gates retain the existing split `atol=rtol=3e-4`
and exact `atol=1e-12, rtol=0` at alpha=0.3, 0.6 and 1.0. The alpha=0.6 exact,
split, far and projected outputs are checked bitwise against a stored FP64
reference fixture; pair Born tensors and model forces/charge derivatives are also
compared against the independent all-pairs evaluation. Other alpha values
have not yet been validated on GPUs.

For small-system tests/validation only:

```python
from erstream.solvers.reference import reference_energy_per_atom, ReferenceTerm

# Differentiable exact erf-regularised all-pairs term; no diagonal or background.
atom = reference_energy_per_atom(r, q, alpha, method="isolated")
# Explicit reciprocal vectors, with Gaussian self and uniform background removed.
atom = reference_energy_per_atom(r, q, alpha, method="ewald", cell=cell,
                                 accuracy=1e-14)  # "reference" aliases "ewald"
# Single-frame mace-er-style (1,N,3)/(1,N,1) validation interface.
term = ReferenceTerm(alpha, method="reference", accuracy=1e-14)
```

The periodic reference matches mace-er's **long-range term**, not a full
real-space-plus-reciprocal Coulomb Ewald calculation. It includes charged-cell
backgrounds and supports general nonsingular 3D cells with row lattice vectors;
slabs/wires are not exposed. Energies are in eV, positions/cells in angstrom,
and charges in electron units. Sum atom energies before differentiating to get
forces and dE/dq. The reciprocal cutoff is `2*alpha*sqrt(-log(accuracy))`;
`accuracy` controls a Gaussian envelope, so validate truncation by increasing
`k_cutoff` or decreasing `accuracy`. These dense O(N^2)/O(NK) FP64 oracles never
enter production dispatch. PME/reference checks retain `atol=1e-8, rtol=1e-4`
with a sufficiently resolved order-6 mesh.

Mixed MACE models default to `radial` when the run resolves the one-hop
Z*(pair) method (MACE-ER-T1) and, for two-interaction models (MACE-ER-T2),
`compiled_epilogues` when `kernels=None`
(the omitted default) and each kernel's model validator accepts the resolved
model. Multi-hop runs keep the native radial MLP by default (no measured speed
gain); an explicit `radial` request uses tables there, composed with compiled
epilogues. The radial default additionally requires the load-time accuracy check:
the FP64 table of every layer is compared with the exact FP64 radial MLP at
four interior points of each of its 8192 intervals over [0.125 angstrom, cutoff];
value and radial-derivative errors must stay below `1e-8` of the layer's largest
magnitude (six times below the FP32 unit roundoff that the mixed network already
applies to the native MLP output). Tables are built once per process and model
signature. With radial tables the compiled epilogues keep their other chains;
the radial basis and MLP chains are owned by the table.
The signature is computed after precision/cuEq conversion and freezing. Use
`kernels={}` or `kernels='none'` to disable the defaults, including when
resolving a signature for another explicit kernel. Explicit mappings are never
augmented; FP64 (the reference) and experimental FP32 have no defaults. `radial`
and `compiled_epilogues` support automatic tiles; other kernels still require
explicit tiles. Plans/receipts record `kernels`, `kernels_config` (including
signature), `kernels_defaulted`, `kernels_default_reason` and `kernels_default`
(per-kernel decision, `radial_accuracy_check` with maximum absolute/relative
value and derivative errors). An explicit `radial` request records its check
without requiring it to pass. Explicit requests retain their CUDA-graph
admission checks.

Evaluator defaults require no CUDA graphs and no force-term reporting.
Incompatible requests keep the native modules; the plan records
`kernels_defaulted=False` and `kernels_default_reason`. Direct `load_model`
calls resolve the architecture's Z*(pair) method and record the decision in
`kernels_default`.


Pair strain response: rotation-invariant MACE raw charges give
symmetric U. The multi-hop method, with or without compiled epilogues,
evaluates six strain lanes and mirrors the upper triangle by default.
Set ERS_BORN_SYMMETRIC_U=0 before importing ERStream to restore nine independent
lanes. The evaluator plan and CLI run metadata record symmetric_u. Periodic and isolated
multi-device workers reuse TileSet and the same response dispatch, and inherit
this environment setting; there is no separate worker strain loop.

## Slab boundaries and the ASE calculator

Exactly two periodic axes select a slab. The vacuum-padded cell is used for PME together with the pinned
mace-er slab correction (Yeh–Berkowitz with the Ballenegger extension and a uniform neutralizing background for
charged slabs). `solver_kwargs={'slab_open_axis_length': L}` replaces the open cell vector with length `L` along the
slab normal before the PME mesh is sized; other slab solver options are refused. Requirements:

- the occupied slab must be contiguous and span less than half of the open-axis period; positions may cross the
  nominal open boundary and are unwrapped internally;
- the empty gap along the normal must exceed the cutoff plus the skin, so no local edge crosses an open-axis image;
- wires (one periodic axis), degenerate or left-handed cells, and slab virial/stress are refused.

On several GPUs the slab correction all-reduces three FP64 moments; distributed PME is unchanged.

```python
from erstream.ase import ERStreamCalculator

atoms.calc = ERStreamCalculator(
    'trusted.model', devices=[0], precision='fp64', tiles=(2, 2, 3),
    compute_born=False,
    solver_kwargs={'slab_open_axis_length': 120.0},  # slab only, optional
)
energy = atoms.get_potential_energy()
forces = atoms.get_forces()
charges = atoms.get_charges()
z_pair = atoms.calc.get_property('born', atoms)  # (N, 9), row-major
atoms.calc.close()
```

Options are forwarded to `build_evaluator`. Energies are in eV, forces in eV/angstrom, stress in eV/angstrom^3 in
ASE Voigt order, and charges are the native projected per-atom charges. Stress requires three periodic axes and no
field. One evaluator is kept across position and cell updates; changes of atom numbers or `pbc` rebuild it, and a
cell change beyond the mesh-spacing tolerance (default 10%) raises. Call `close()` explicitly to release workers.
The ASE path copies outputs to the host every step; use the native CLI loop for production MD.

## Short-range MACE models

Plain `ScaleShiftMACE` checkpoints (one or two interactions), and MACE-ER checkpoints whose selected long-range head
is disabled, run as short-range models on one device with periodic or open boundaries. No electrostatic solve,
charge projection or PME mesh is built. `energy_long_range` is zero; `raw_charge`, `charge` and `dE_dq` are `None`;
the ASE calculator does not provide charges or `born`. Periodic virial and stress are supported. Z*(pair) requests,
`born_every`, external fields, slabs, multiple devices, explicit pair schedules and non-general execution schedules
are refused. Owner pruning is disabled for short-range models (recorded as `short_range_notes` in the plan). The CLI
gate skips the charge comparison and reports why.

## Hessian-vector products and low-frequency modes

`ev.hessian_vector_product(v, method='fd', step=1e-3)` returns the fixed-cell Cartesian H v, shape (N, 3), in
eV/angstrom^2 for a dimensionless direction `v`, including the local network, global electrostatics, charge
projection and charge response. It uses a Richardson-extrapolated central difference: four displaced force calls per
nonzero product, with `step` a displacement length in angstrom. Evaluate the reference geometry once first. FP64
(including the backbone) is required unless `require_fp64=False` is passed. Displacements that would trigger a
topology rebuild, a mesh-membership change or replanning are refused, as are external fields.

```python
from erstream.vibrations import lowest_modes

ev(positions)
hv = ev.hessian_vector_product(direction)
result = lowest_modes(ev, k=8, dense_threshold=3000)
frequencies_cm1 = result.frequencies   # negative values denote imaginary modes
cartesian_modes = result.modes         # shape (k, N, 3), unit mass norm
```

`lowest_modes` returns the smallest eigenvalues of the mass-weighted Hessian with translations (and, for isolated
clusters, rotations) projected out. When 3N is at most `dense_threshold` it assembles the projected matrix from one
product per internal degree of freedom and diagonalizes it, reporting the operator asymmetry and residuals. Above the
threshold, or with `solver='iterative'`, an experimental preconditioned block LOBPCG solver is used; check it against
the dense path where possible. Failure to converge within `maxiter` raises `ModeConvergenceError` with the best
result attached. The finite-difference error limits the attainable frequency accuracy: check convergence with
respect to `step` for each model and geometry. The ASE calculator exposes the same product method.

## Water seed builder

`tools/build_droplet.py` builds large water droplets or boxes from an equilibrated seed by translating whole
molecules:

```bash
python tools/build_droplet.py --atoms 10000000 --input equilibrated.extxyz \
  --seed-kind droplet --output droplet-10m.npz
python tools/build_droplet.py --atoms 10000000 --input equilibrated-bulk.npz \
  --seed-kind bulk --output droplet-10m.npz
```

The input must contain intact waters; bulk seeds need a fully periodic orthorhombic cell and droplet seeds open
boundaries. Exactly `ceil(N/3)` complete waters are selected around the centre. Seams are checked for overlaps
(`--min-oo`, default 2.0 angstrom; `--min-interatomic`, default 0.8 angstrom); a droplet core may lose whole waters at
the seams, and construction is refused if that changes the density by more than 1%. The output records the densities
before and after cleanup. Without an input seed, an unrelaxed lattice requires an explicit `--density` and must be
equilibrated before dynamics.

## Mixed-precision policy

`precision='mixed'` converts every non-protected floating module of a MACE checkpoint to FP32, whatever its stored
dtype, and keeps the protected heads (`readouts`, `charge_readouts`, `atomic_energies_fn`, `scale_shift`,
`long_range_energy`) and floating root state in FP64. Positions, cell, charge outputs, the long-range solve and
integration stay FP64. The conversion happens before cuEquivariance conversion, and the original protected modules
are restored afterwards; the input checkpoint is never overwritten. `ev.plan['precision_policy']` records the stored
and resolved dtypes, and planner and calibration caches include it.
