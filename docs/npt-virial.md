# Periodic virial and cell dynamics

`build_evaluator(..., compute_virial=True)` or `set_compute_virial(True)` enables
`virial` (host 3x3, eV), `virial_dev` (device tensor), and `stress` (host 3x3,
eV/angstrom^3). The pinned mace-er convention is `W = -dE/d(sym strain)` and
`stress = -W/volume`. Electric fields and open boundaries refuse virials.
The default is off: no strain graph, edge-gradient output, virial tensor or
virial collective is created in force-only NVE/NVT evaluations.

Each tile differentiates its owned energies plus projected charge adjoint.
The symmetric contraction `-sym(vec.T @ grad_vec)` includes every edge needed
by those outputs, including intermediate halo edges of message passing.
Ownership is on the energy/charge outputs; masking halo-edge gradients would
lose derivatives. Padding edges are inert. Rank partials are summed with NCCL.
The long-range strain derivative uses the unchanged mace-er term, so its
real-space corrections and Coulomb scaling are retained; projection has no
explicit cell dependence. Lean PME already supplies a cell gradient via its
reciprocal virial. Distributed PME now sums the same spectral expression over
y-slabs, with the charged background correction applied once on rank zero.

`set_cell` and `set_cell_device` invalidate cached results, but retain topology.
At a build we save unwrapped fractional coordinates `s0 = r0 @ inv(H0)` and
`H0`. At each step the skin bound is

```
d = max_i |r_i - s0_i @ H|
b = max_{c in {-1,+1}^3} |c @ (H - H0)|
rebuild iff d + b > skin/2
```

The eight corners bound deformation over the full relative fractional box,
including shear and periodic crossings. This is conservative: an omitted pair
that is now inside cutoff has fractional components bounded by
`(cutoff + 2*d)/current_cell_height`. With the cell-height guard and the skin
bound these are within `[-1,1]`, and its edge displacement is at most `2*d+b`,
which is bounded by the skin. Thus every newly needed edge was a build-time
candidate. The reference changes only on an actual build, so small deformations
accumulate. Zero skin, changed Born topology and changed atom types still rebuild.
Wrapped jumps conservatively rebuild to regenerate integer image labels.

Tile ownership/halo graphs and integer images persist between builds. Every
rank refreshes its image-offset cell before pass 1, including retained graphs;
edge vectors, cutoff filtering, Born image coordinates and PME use the current,
unchanged caller positions and cell. Crossing a fractional tile boundary does
not require reassignment while the existing halo remains valid. No coordinate
rescaling or approximation is passed to the model. The device setter currently
copies nine values to the host for validation; this is not a capture-safe path.

PME mesh dimensions stay fixed for the evaluator lifetime. Let
`F = solve(initial_cell, current_cell)` for row-vector cells. Every singular
value of `F` must remain within `1 +/- mesh_spacing_tolerance` (default 0.1).
This bounds spacing drift along every direction, including shear, relative
to the initial mesh; rigid rotations do not consume the budget. An excessive
deformation raises before changing state. This limit bounds mesh drift, not
PME accuracy. Start a new evaluator with an appropriate mesh for larger changes.
The existing tile cell-list requirement (cell heights >= 3*(cutoff+skin)) also
continues to apply.

See `examples/periodic-npt.yaml`. CLI modes `npt`/`nph` use upstream MTKNPT/MTKNPH;
`relax-cell` uses FIRE2 with `relax_cell`. All three enable virial automatically.
`pressure_au` is eV/angstrom^3; `pdamp_fs` and `tau_fs` are converted to ASE time.
`cell` accepts `isotropic`, `orthorhombic`, or `full`. `tchain`/`tloop` are forwarded
to NPT. `smax` is the cell-relaxation stress tolerance in eV/angstrom^3.
MD checkpoints include the upstream cell/barostat state; FIRE2 resume is refused.

CPU gates use a tiny random two-layer MACEER and a triclinic two-water box,
including a molecule across a periodic boundary. They check all six strain
components, tiling, Born coexistence, cell invalidation, and upstream MD/restart.
The upstream DistributedEvaluator's neighbor search requires CUDA; CPU comparison
replaces only that search with an independent ASE neighbor list. Native upstream
comparison and multi-GPU reductions are opt-in GPU tests:

```sh
PYTHONPATH=src python -m pytest -q tests/test_virial.py -m gpu --model MODEL --structure PERIODIC_STRUCTURE
```

Run under a guarded `__main__` entrypoint as required by the spawn-based engine.
GPU gates use FP64, a matched PME mesh/order, central symmetric strain (relative
1e-6), and native evaluator virial agreement (absolute 1e-9 eV). These are numerical
implementation gates, not validation of the random model's physical accuracy.
MD ensemble sampling and sustained GPU dynamics require separate validation.

The planner's force-only coefficients are unchanged. With virial enabled it
adds a conservative exposed edge-cotangent allowance (24 bytes per candidate
edge plus at most `hops * PAD_EDGES` dummy edges), 24 bytes per global atom for
strained coordinates, and three FP64 3x3 tensors. Candidate reports expose this
as `virial_bytes`. Evaluator/CLI planning also adds a conservative 32 bytes per
full mesh point to the PME allowance for the optional spectral virial workspace
(a full-mesh bound even when distributed). These are allocation estimates, not
GPU memory calibration. Born responses and `response='retain'` still require
explicit tile counts.
