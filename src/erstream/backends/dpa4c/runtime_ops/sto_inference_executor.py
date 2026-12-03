# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Explicit single-replica BEC inference schedule with invocation-owned head VJPs.

This is a narrow inference adapter, not a training or higher-derivative API.
The frozen upstream atomic model still owns masks, statistics and charge filters.
Only the descriptor kernel and evaluator dispatch are scoped adapters; no joint
source rewriting is used. Calls on the adapted model must remain exclusive.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
import importlib
import os
from pathlib import Path
from types import MethodType

import torch


@dataclass
class Invocation:
    descriptor: object = None
    state: object = None
    inputs: object = None
    energy_leaf: object = None
    energy_derivative: object = None

    def retire_reverse(self, outputs):
        """Release this invocation's references after same-stream native consumption.

        Returned observables must own distinct storage. The CUDA caching
        allocator orders reuse on the current stream; no device sync is needed.
        External owners retain their references and are never modified here.
        """
        def tensors(value):
            if isinstance(value, torch.Tensor):
                yield value
            elif isinstance(value, (tuple, list)):
                for item in value:
                    yield from tensors(item)
        fields = ('descriptor', 'state', 'inputs', 'energy_leaf', 'energy_derivative')
        for name in fields:
            for buffer in tensors(getattr(self, name)):
                if any(torch._C._is_alias_of(buffer, output) for output in outputs):
                    raise RuntimeError('reverse observable aliases invocation buffer: ' + name)
        for name in fields:
            setattr(self, name, None)


ACTIVE = ContextVar("sto_executor_invocation", default=None)

# The buffer contract is also written into the experiment receipt. No returned
# observable may alias these intermediates. The native call consumes them on
# the current stream; Python release is not used to signal GPU completion.
BUFFER_PLAN = {
    "descriptor": dict(owner="invocation", producer="descriptor forward", last_reader="charge VJP", writable=False),
    "state": dict(owner="invocation", producer="descriptor forward", last_reader="paired reverse", writable=False),
    "energy_derivative": dict(owner="invocation", producer="fitting input VJP", last_reader="paired reverse", writable=False),
    "born_derivative": dict(owner="invocation", producer="charge VJP", last_reader="paired reverse", writable=False),
    "energy_seed": dict(owner="invocation", producer="atomic statistics VJP", last_reader="weighted tile", writable=False),
    "weighted_tile": dict(owner="native call", producer="weighted combination", last_reader="node VJP", writable=True),
    "observables": dict(owner="caller", producer="final assembly", last_reader="caller", writable=False),
}


def execution_buffer_plan():
    """Expose the selected ownership transition in each experiment receipt."""
    plan = {key: dict(value) for key, value in BUFFER_PLAN.items()}
    if os.environ.get("STO_EXECUTOR_REUSE_DESCRIPTOR") == "1":
        plan["descriptor"].update(writable=True,
            transition="Each charge tile is overwritten only after its input VJP finishes",
            next_role="born_derivative")
        plan["born_derivative"].update(storage="invocation-owned descriptor storage")
    return plan


def dual_operation(operation, *args):
    """Named instrumentation boundary; operation itself belongs to the executor."""
    return operation(*args)


@contextmanager
def owned_fitting(atomic_model, invocation):
    from deepmd.kernels.cuda.graph_fitting import energy_and_input_gradient, fitting_eligible
    fit = atomic_model.fitting_net
    if fit.training or not fitting_eligible(fit):
        raise ValueError("executor requires eligible frozen energy fitting")
    sentinel = object()
    previous = fit.__dict__.get("call_graph", sentinel)

    def call_graph(self, descriptor, atype, gr=None, g2=None, h2=None, fparam=None, aparam=None):
        if fparam is not None or aparam is not None or descriptor.device.type != "cuda":
            raise ValueError("unsupported fitting inputs")
        if invocation.energy_leaf is not None:
            raise RuntimeError("multiple energy fitting calls in one invocation")
        # Copy directly into owned FP32 storage: avoid .to(...).clone() creating
        # an additional conversion temporary when the descriptor view is FP64.
        with torch.no_grad():
            workspace = torch.empty(descriptor.shape, dtype=torch.float32, device=descriptor.device)
            workspace.copy_(descriptor)
            energy, derivative = energy_and_input_gradient(
                self, workspace, atype.contiguous(),
                torch.ones(descriptor.shape[0], dtype=torch.float64, device=descriptor.device),
                self.bias_atom_e.to(torch.float64).reshape(-1, 1)[:, 0].contiguous())
        invocation.energy_derivative = derivative
        invocation.energy_leaf = energy.detach().requires_grad_(True)
        return {self.var_name: invocation.energy_leaf}

    fit.call_graph = MethodType(call_graph, fit)
    try:
        yield
    finally:
        if previous is sentinel:
            del fit.call_graph
        else:
            fit.call_graph = previous


class InferenceExecutor:
    def __init__(self, operation, record):
        self.operation = operation
        self.record = record
        self.pair_tables = None
        if record.get("folded_pair_tables"):
            from erstream.backends.dpa4c.runtime_ops.sto_pair_tables import PairTables
            self.pair_tables = PairTables()
        self.calls = dict(forward=0, paired_backward=0, descriptor_donations=0)
        self.early_heads = os.environ.get("STO_EXECUTOR_EARLY_HEADS") == "1"
        self.retire_reverse = os.environ.get("DPA4CLR_RETIRE_REVERSE") == "1"
        if self.retire_reverse and not self.early_heads:
            raise ValueError("reverse retirement requires completed early head VJPs")
        self.tiled_charge = os.environ.get("STO_EXECUTOR_TILED_CHARGE") == "1"
        self.reuse_descriptor = os.environ.get("STO_EXECUTOR_REUSE_DESCRIPTOR") == "1"
        if self.reuse_descriptor and not self.tiled_charge:
            raise ValueError("descriptor donation requires completed, independent tiled head VJPs")
        self.charge_graphs = None
        if os.environ.get("STO_EXECUTOR_CHARGE_GRAPH") == "1":
            if not self.tiled_charge:
                raise ValueError("charge graph requires bounded charge tiles")
            from erstream.backends.dpa4c.runtime_ops.sto_charge_graph import ChargeGraphs
            self.charge_graphs = ChargeGraphs()
        if self.tiled_charge and not self.early_heads:
            raise ValueError("tiled charge requires the early-head schedule")

    def charge_and_derivative(self, local, captured, types, n_owned):
        from deepmd.kernels.cuda.graph_fitting import node_tile
        features = captured["features"]
        if captured["rot_mat"] is not None or len(features) != n_owned:
            raise ValueError("tiled charge requires scalar node-local whole-system features")
        raw = torch.empty(n_owned, device=features.device, dtype=features.dtype)
        if self.reuse_descriptor:
            invocation = ACTIVE.get()
            if invocation is None or invocation.energy_derivative is None:
                raise RuntimeError("descriptor owner or completed energy VJP is missing")
            owned = invocation.descriptor
            if owned.dtype != torch.float32 or owned.shape != features.shape or not owned.is_contiguous():
                raise ValueError("descriptor donation contract mismatch")
            if owned.untyped_storage().data_ptr() == invocation.energy_derivative.untyped_storage().data_ptr():
                raise ValueError("energy and charge derivatives require distinct storage")
            # No descriptor is an observable. Energy fitting has already
            # completed; each node-local charge VJP finishes before its tile
            # is overwritten. Features may alias this storage, but no future
            # charge tile reads the retired tile and no cross-node operation
            # occurs until all raw charges have been collected for PME.
            born_d = owned.detach()
            self.calls["descriptor_donations"] += 1
        else:
            born_d = torch.empty(features.shape, device=features.device, dtype=torch.float32)
        for begin in range(0, n_owned, node_tile()):
            end = min(begin + node_tile(), n_owned)
            leaf = features[begin:end].detach().requires_grad_(True)
            if self.charge_graphs is None:
                charge = local.charge_fitting.call_graph(leaf, types[begin:end], gr=None)["charge"].reshape(-1)
                (gradient,) = torch.autograd.grad(charge.sum(), leaf)
            else:
                charge, gradient = self.charge_graphs.run(local.charge_fitting, leaf, types[begin:end])
            with torch.no_grad():
                raw[begin:end].copy_(charge)
                # This FP64->FP32 cast is the descriptor cast's original VJP.
                born_d[begin:end].copy_(gradient)
            del leaf, charge, gradient
        return raw, born_d

    def descriptor_forward(self, descriptor, graph, atype, spin=None):
        from deepmd.kernels.cuda.dpa4c import graph_compress
        invocation = ACTIVE.get()
        if invocation is None or invocation.descriptor is not None or spin is not None:
            raise ValueError("executor requires one non-spin descriptor per invocation")
        constants = graph_compress.compressed_operator_arguments(descriptor, spin)
        if self.pair_tables is not None:
            constants = self.pair_tables.prepare(descriptor, constants)
        inputs = (graph.edge_vec.contiguous(), graph.edge_index.contiguous(),
                  graph.edge_mask.contiguous(), graph.destination_order.contiguous(),
                  graph.destination_row_ptr.contiguous(), atype.contiguous(),
                  *constants,
                  bool(graph.destination_sorted), int(descriptor.lmax), *descriptor._compression_scalars)
        with torch.no_grad():
            forward = (getattr(torch.ops, self.record["namespace"]).dpa4c_graph_compress
                       if self.pair_tables is not None else torch.ops.deepmd.dpa4c_graph_compress)
            desc, state = forward(*inputs)
        invocation.descriptor = desc.detach().requires_grad_(True)
        invocation.state, invocation.inputs = state, inputs
        self.calls["forward"] += 1
        return invocation.descriptor.to(graph.edge_vec.dtype)

    def evaluate(self, model, coord, atype, cell, parts, devices, replicas, *,
                 compute_virial, compute_born, charge_spin, eps_inf, long_range_energy,
                 charge_filter, atype_device, assembly_precision):
        from deepmd_lr.born import screening_factor
        from deepmd_lr.model.lr_model import _is_compressed
        from deepmd_lr.nvalchemi.driver import (_condition_on, _current_device,
             _long_range_global, charges_from_capture, partition_graph)
        if ACTIVE.get() is not None:
            raise RuntimeError("reentrant inference is unsupported")
        if not compute_born or len(parts) != 1 or len(devices) != 1 or not parts[0].is_whole_system:
            raise ValueError("executor requires BEC and one whole-system replica")
        if assembly_precision != "float64":
            raise ValueError("executor preserves FP64 final accumulation")
        home, dtype = coord.device, coord.dtype
        device, part = torch.device(devices[0]), parts[0]
        if device != home:
            raise ValueError("executor requires the coordinate device")
        local = replicas[device]
        if local.training or not local.has_long_range or not _is_compressed(local):
            raise ValueError("executor requires frozen compressed LR model")
        if (getattr(local, "has_multipoles", False) or getattr(local, "has_charge_envelope", False)
                or getattr(local, "zbl", None) is not None):
            raise ValueError("executor supports charge-only DPA4C models without ZBL or a charge envelope")
        invocation = Invocation()
        token = ACTIVE.set(invocation)
        try:
            with _current_device(device):
                condition = _condition_on(local, charge_spin, device, dtype)
                graph, types, node_coord = partition_graph(part, coord, atype,
                    float(local.get_rcut()), device, dtype, requires_grad=False, with_csr=True)
                if graph.destination_row_ptr is None:
                    raise ValueError("executor requires destination CSR")
                if self.record.get("requires_full_reciprocal_graph"):
                    nlist = part.neighbor_list_on(device)
                    if (nlist.__class__.__module__ != "erstream.backends.dpa4c.runtime_ops._generated_destination_nlist"
                            or not nlist._identity or nlist.rows != part.n_node
                            or nlist.n_node != part.n_owned):
                        raise ValueError("reciprocal gather requires the retained full-system symmetric graph producer")
                    if os.environ.get("STO_RECIPROCAL_VALIDATE") == "1" and part.n_node <= 10000:
                        from collections import Counter
                        mask = graph.edge_mask
                        ids = graph.edge_index[:, mask].cpu().numpy().T
                        vectors = graph.edge_vec[mask].detach().cpu().numpy()
                        edges = Counter((int(i), int(j), *map(float, v)) for (i, j), v in zip(ids, vectors))
                        reverse = Counter((int(j), int(i), *map(float, -v)) for (i, j), v in zip(ids, vectors))
                        if edges != reverse:
                            raise ValueError("graph lacks exact reciprocal edge vectors")
                        self.calls["reciprocal_graph_checks"] = self.calls.get("reciprocal_graph_checks", 0) + 1
                graph.edge_vec = graph.edge_vec.detach().requires_grad_(True)
                with local._capturing_backbone(types) as captured, owned_fitting(local.atomic_model, invocation):
                    atomic = local.atomic_model.forward_common_atomic_graph(graph, types, charge_spin=condition)
                if not captured or captured["edge_vec"] is not graph.edge_vec:
                    raise RuntimeError("lost backbone capture")
                if self.tiled_charge:
                    raw, tiled_born_d = self.charge_and_derivative(local, captured, types, part.n_owned)
                else:
                    raw, _envelope, _contacts = charges_from_capture(local, captured, types, part.n_owned)
                atom_energy = atomic["energy"].reshape(-1).detach().to(home, dtype)

                def head_derivatives():
                    # Atomic-model masks and output statistics determine the
                    # upstream seed. Never replace this VJP with all-ones.
                    if self.tiled_charge:
                        born_d = tiled_born_d
                    else:
                        (born_d,) = torch.autograd.grad(raw.sum(), invocation.descriptor)
                    energy = atomic["energy"].reshape(-1)[:part.n_owned].sum()
                    (seed,) = torch.autograd.grad(energy, invocation.energy_leaf)
                    return born_d, seed.to(torch.float32).reshape(-1).contiguous()

                if self.early_heads:
                    # Both local head VJPs are independent of global PME.
                    # End the feature lifetime before allocating FFT/virial
                    # workspaces. Kept outputs never alias these features.
                    born_d, seed = head_derivatives()
                    raw = raw.detach()
                    captured.clear()
                    atomic.clear()
                    invocation.descriptor = invocation.energy_leaf = None
                result = _long_range_global(local, coord, cell, raw.detach().to(home, dtype), home, dtype,
                    compute_virial=compute_virial, atype=atype if atype_device is None else atype_device,
                    charge_spin=charge_spin, term=long_range_energy, charge_filter=charge_filter)
                if not self.early_heads:
                    born_d, seed = head_derivatives()
                owned = part.views(home, dtype)["owned"]
                weights = result["dE_dq"][owned].to(raw.device, raw.dtype).to(torch.float64).contiguous()
                if born_d.shape != invocation.energy_derivative.shape or raw.numel() != len(born_d):
                    raise ValueError("head VJP shape mismatch")
                force, born, virial_tiles = dual_operation(self.operation, born_d,
                    invocation.energy_derivative, weights, seed, invocation.state, *invocation.inputs)
                self.calls["paired_backward"] += 1
                if self.retire_reverse:
                    invocation.retire_reverse((force, born, virial_tiles))
                    # Release local aliases too, including the tiled-head alias
                    # captured by head_derivatives. No further reverse reader exists.
                    del born_d, seed, weights
                    if self.tiled_charge:
                        tiled_born_d = None
                    captured.clear()
                    atomic.clear()
                    del graph, types, node_coord
                    self.calls["reverse_retirements"] = self.calls.get("reverse_retirements", 0) + 1
                born.diagonal(dim1=1, dim2=2).add_(result["charge"][:, None])
                born.mul_(screening_factor(eps_inf))
                force = force.reshape(part.n_node, 3).detach().to(home, dtype)
                result.update(born_charge=born, energy_short_range=atom_energy.sum(),
                    atom_energy_short_range=atom_energy, force_local=force,
                    force=force + result["force_long_range"], execution="joint", assembly_precision=assembly_precision)
                result["energy"] = result["energy_short_range"] + result["energy_long_range"]
                result["atom_energy"] = atom_energy + result["atom_energy_long_range"]
                if compute_virial:
                    v = virial_tiles.sum(0).reshape(3, 3).detach().to(home, dtype)
                    result["virial_local"] = 0.5 * (v + v.T)
                    result["virial"] = result["virial_local"] + result["virial_long_range"]
                result["charge"] = result["charge"] * screening_factor(eps_inf)
                return result
        finally:
            ACTIVE.reset(token)


@contextmanager
def inference_executor(candidate):
    from deepmd.kernels.cuda.dpa4c.graph_compress import ensure_registered
    from deepmd_lr.nvalchemi import joint
    ensure_registered()
    from erstream.backends.dpa4c.build import read_native_record
    record = read_native_record(candidate)
    if record["status"] != "built" or not record.get("energy_seed"):
        raise ValueError("executor requires the explicit-seed kernel ABI")
    library = Path(record["library"])
    assert hashlib.sha256(library.read_bytes()).hexdigest() == record["library_sha256"]
    from erstream.backends.dpa4c.native_loader import load_library_once
    load_library_once(library, namespace=record["namespace"], expected_sha256=record["library_sha256"])
    if record.get("requires_tile_abi") or record.get("native_tile_limit", 32768) != 32768:
        from erstream.backends.dpa4c.build import inspect_native_abi
        if inspect_native_abi(library) != {"native_tile_limit": record["native_tile_limit"], "namespace": record["namespace"]}:
            raise ValueError("compiled native tile ABI differs from the execution recipe")
    executor = InferenceExecutor(getattr(torch.ops, record["namespace"]).dpa4c_graph_compress_backward, record)
    graph_module = importlib.import_module("deepmd.kernels.cuda.dpa4c.graph_compress")
    original_forward, original_joint = graph_module.dpa4c_graph_compress, joint.evaluate_joint
    graph_module.dpa4c_graph_compress, joint.evaluate_joint = executor.descriptor_forward, executor.evaluate
    try:
        yield executor
    finally:
        graph_module.dpa4c_graph_compress, joint.evaluate_joint = original_forward, original_joint
