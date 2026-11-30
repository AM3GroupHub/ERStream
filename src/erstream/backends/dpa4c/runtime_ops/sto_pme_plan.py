# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Compile a restricted PME lifetime schedule; preserve upstream arithmetic.

This first planner lowers a dependency-checked PME schedule to Python calls to
the existing kernels. It does not implement FFTs or support training. The
original implementation is retained for every unsupported call contract.
"""
import ast
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import inspect
from pathlib import Path
from ..compat.toolkit_ops import producer_source, require_installed

import torch


@dataclass(frozen=True)
class Operation:
    name: str
    reads: tuple[str, ...]
    writes: tuple[str, ...]


OPERATIONS = (
    Operation("spread", ("positions", "charges", "cell"), ("mesh_grid",)),
    Operation("rfft", ("mesh_grid",), ("mesh_fft",)),
    Operation("convolve", ("mesh_fft", "k_squared", "moduli", "alpha", "volume"), ("convolved_mesh",)),
    Operation("spectral_virial", ("mesh_fft", "convolved_mesh", "k_vectors", "k_squared", "alpha"), ("virial",)),
    Operation("irfft", ("convolved_mesh",), ("potential_mesh",)),
    Operation("gather", ("potential_mesh", "positions", "charges", "cell"), ("raw_energies", "gathered_force")),
    Operation("corrections", ("raw_energies", "charges", "cell", "alpha", "volume"), ("energies", "charge_grads")),
)
EXTERNAL = {"positions", "charges", "cell", "k_squared", "moduli", "alpha", "volume", "k_vectors"}
TEMPORARIES = {"mesh_grid", "mesh_fft", "convolved_mesh", "potential_mesh", "raw_energies"}


def lifetime_plan():
    available = set(EXTERNAL)
    producers, last_use = {}, {}
    for index, op in enumerate(OPERATIONS):
        if not set(op.reads) <= available:
            raise ValueError(f"unsatisfied dependencies: {op.name}")
        for name in op.writes:
            if name in available:
                raise ValueError(f"multiple producers: {name}")
            producers[name] = index
        for name in op.reads:
            last_use[name] = index
        available.update(op.writes)
    return dict(operations=[asdict(op) for op in OPERATIONS],
                buffers={name: dict(producer=OPERATIONS[producers[name]].name,
                    last_reader=OPERATIONS[last_use[name]].name,
                    owner="PME invocation", aliases=["mesh_fft_raw"] if name == "mesh_fft" else [],
                    release_after=last_use[name]) for name in TEMPORARIES},
                contract=dict(batch=1, dtype="float64", derivatives="first only",
                    mesh="unchanged", stream="current", storage_reuse="PyTorch stream-ordered allocator",
                    fft_strides="preserved; no forced contiguous copy"))


def lower_lifetimes(original, output):
    source, profile = producer_source(original, "_pme_reciprocal_space_impl")
    module = ast.parse(source)
    function = module.body[0]
    body = function.body

    def assignment(name):
        found = [node for node in body if isinstance(node, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)]
        assert len(found) == 1, name
        return found[0]

    def conditional(name, first=False):
        found = [node for node in body if isinstance(node, ast.If)
                 and isinstance(node.test, ast.Name) and node.test.id == name]
        assert (len(found) == 2 if first else len(found) == 1), name
        return found[0]

    # Toolkit-Ops 0.5.0 explicitly retires these buffers before our reschedule.
    # Remove only its exact known last-use statements before relocating them.
    releases = [n for n in body if isinstance(n, ast.Delete)
                and ast.unparse(n) in ("del mesh_grid", "del mesh_fft")]
    conditional_releases = [n for n in body if isinstance(n, ast.If)
                and ast.unparse(n.test) == "not need_virial_output"]
    if profile == '0.5.0':
        assert len(releases) == 2, "unexpected Toolkit-Ops lifetime source"
        assert len(conditional_releases) == 1 and not conditional_releases[0].orelse
        assert len(conditional_releases[0].body) == 1
        assert ast.unparse(conditional_releases[0].body[0]) == "del convolved_mesh"
        for release in releases + conditional_releases:
            body.remove(release)
    else:
        assert not releases and not conditional_releases
    virial_init = assignment("virial")
    virial_if = conditional("need_virial_output")
    assert isinstance(virial_if.body[0], ast.If)
    assert ast.unparse(virial_if.body[0].test) == "compute_virial"
    assert ast.unparse(virial_if.body[1]) == ("del mesh_fft_raw, convolved_mesh" if profile == "0.5.0" else "del mesh_fft_raw")
    virial_compute = virial_if.body.pop(0)
    virial_if.body.pop(0)
    body.remove(virial_init)
    potential = assignment("potential_mesh")
    where = body.index(potential)
    body[where:where] = [virial_init, virial_compute, ast.parse("del mesh_fft_raw, mesh_fft").body[0]]
    body.insert(body.index(assignment("mesh_fft"))+1, ast.parse("del mesh_grid").body[0])
    body.insert(body.index(potential)+1, ast.parse("del convolved_mesh").body[0])
    # The selected first-gradient path uses fused gather-with-force and does
    # not enter the later cache_forces/higher-order fallback branches.
    gather = conditional("compute_forces", first=True)
    body.insert(body.index(gather)+1, ast.parse("del potential_mesh").body[0])
    correction = conditional("compute_charge_gradients")
    body.insert(body.index(correction)+1, ast.parse("del raw_energies").body[0])
    ast.fix_missing_locations(module)
    lowered = ast.unparse(module)+"\n"
    output.write_text(lowered)
    namespace = dict(inspect.unwrap(original).__globals__)
    exec(compile(lowered, str(output), "exec"), namespace)
    return namespace[original.__name__], dict(
        source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        lowered_sha256=hashlib.sha256(lowered.encode()).hexdigest(),
        toolkit_profile=profile, schedule=lifetime_plan())


_active_head_primer = None


@contextmanager
def pme_plan(output, *, prime=False, lifetimes=False, spectral=False, prime_heads=False, toolkit_ops="0.4.1"):
    global _active_head_primer
    require_installed(toolkit_ops)
    from deepmd_lr.nvalchemi.evaluator import DistributedEvaluator
    from nvalchemiops.torch.interactions.electrostatics import pme
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    original = pme._pme_reciprocal_space_impl
    original_call = DistributedEvaluator.__call__
    original_virial = pme._compute_pme_reciprocal_virial
    signature = inspect.signature(original)
    record = dict(prime=prime, lifetimes=lifetimes, spectral=spectral, prime_heads=prime_heads,
                  primed=[], head_shapes=[], planned_calls=0, fallback_calls=0, spectral_calls=0)
    compiled = None
    if lifetimes:
        compiled, provenance = lower_lifetimes(original, output/"pme_lowered.py")
        record.update(provenance)

    def virial(*args, **kwargs):
        from erstream.backends.dpa4c.runtime_ops.sto_spectral_virial import spectral_virial
        if torch.is_grad_enabled():
            return original_virial(*args, **kwargs)
        record["spectral_calls"] += 1
        return spectral_virial(*args, **kwargs)

    if spectral:
        if not lifetimes:
            raise ValueError("spectral reduction requires the restricted lifetime contract")
        compiled.__globals__["_compute_pme_reciprocal_virial"] = virial

    def evaluate(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        v = bound.arguments
        supported = (not torch.is_grad_enabled() and v["positions"].dtype == torch.float64
            and v["cell"].numel() == 9 and v["compute_forces"] and v["compute_charge_gradients"]
            and v["compute_virial"] and not v["hybrid_forces"] and not v["cache_forces"]
            and not v["cache_virial"] and not v["cache_charge_gradients"])
        if supported:
            record["planned_calls"] += 1
            return compiled(*args, **kwargs)
        record["fallback_calls"] += 1
        return original(*args, **kwargs)

    primed = set()
    primed_heads = set()
    def call(self, *args, **kwargs):
        if prime_heads:
            from deepmd.kernels.cuda.graph_fitting import node_tile
            fit = self.model.charge_fitting
            n = len(self.atype)
            sizes = {min(n, node_tile()), n % node_tile()} - {0}
            for size in sorted(sizes):
                key = (id(fit), size, self.forces.device)
                if key not in primed_heads:
                    # Match the descriptor's scalar features at the charge
                    # fitting boundary. Compile only the two bounded tile
                    # shapes before graph/descriptor allocation.
                    features = torch.zeros((size, fit.dim_descrpt), device=self.forces.device,
                                           dtype=torch.float64, requires_grad=True)
                    types = self._atype_dev[:size]
                    charge = fit.call_graph(features, types, gr=None)["charge"]
                    (gradient,) = torch.autograd.grad(charge.sum(), features)
                    torch.cuda.synchronize()
                    record["head_shapes"].append(dict(nodes=size, width=fit.dim_descrpt,
                        input_dtype=str(features.dtype), gradient_dtype=str(gradient.dtype)))
                    del features, types, charge, gradient
                    primed_heads.add(key)
        term = self.long_range_energy
        if prime and term.method == "pme":
            mesh = tuple(int(n) for n in term._mesh(self._cell_dev))
            key = (mesh, self.forces.dtype, self.forces.device)
            if key not in primed:
                before = torch.cuda.mem_get_info()
                with torch.no_grad():
                    grid = torch.zeros((1, *mesh), device=self.forces.device, dtype=self.forces.dtype)
                    spectrum = torch.fft.rfftn(grid, norm="backward", dim=(-3,-2,-1))
                    potential = torch.fft.irfftn(spectrum, norm="forward", s=mesh, dim=(-3,-2,-1))
                    torch.cuda.synchronize()
                    del grid, spectrum, potential
                record["primed"].append(dict(mesh=mesh, dtype=str(key[1]),
                    device=str(key[2]), free_before=before[0], free_after=torch.cuda.mem_get_info()[0]))
                primed.add(key)
        return original_call(self, *args, **kwargs)

    if lifetimes:
        pme._pme_reciprocal_space_impl = evaluate
    previous_primer = _active_head_primer
    if prime or prime_heads:
        DistributedEvaluator.__call__ = call
        _active_head_primer = (call, call.__code__, original_call)
    try:
        yield record
    finally:
        pme._pme_reciprocal_space_impl = original
        DistributedEvaluator.__call__ = original_call
        _active_head_primer = previous_primer
