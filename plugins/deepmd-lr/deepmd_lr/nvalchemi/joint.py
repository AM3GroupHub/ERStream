# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Inference-only joint SR/LR edge VJP using the existing compressed kernels.

The global electrostatic calculation differentiates the actual charge projection
and filter. Its raw-charge cotangent and the local energy are then differentiated
together, traversing each descriptor once. Coordinates need no autograd edge
construction: CSR assembly applies the edge-to-coordinate derivative directly.
"""

import os
from types import SimpleNamespace
from typing import Any

import torch


def evaluate_joint(
    model: Any,
    coord: torch.Tensor,
    atype: Any,
    cell: Any,
    parts: list,
    devices: list,
    replicas: dict,
    *,
    compute_virial: bool,
    compute_born: bool,
    charge_spin: Any,
    eps_inf: float,
    long_range_energy: Any,
    charge_filter: Any,
    atype_device: Any,
    assembly_precision: str,
) -> dict:
    """Return total force without inventing separate SR/response force outputs.

    ``force_local`` and ``virial_local`` combine SR and charge response. The separate
    components require additional reverse passes; the reference execution supplies
    those diagnostics. This route is for evaluation, not force-loss training.
    """
    from deepmd.kernels.cuda.edge_force_virial import (
        edge_force_virial,
        ensure_registered,
    )

    from deepmd_lr.born import screening_factor
    from deepmd_lr.model.lr_model import _is_compressed, require_one_hop
    from deepmd_lr.nvalchemi.driver import (
        _born_charges_partitioned,
        _condition_on,
        _csr_views,
        _current_device,
        _Launched,
        _long_range_global,
        charges_from_capture,
        partition_graph,
    )
    from deepmd_lr.nvalchemi.fitting import tiled_energy_fitting

    if assembly_precision not in ("float32", "float64"):
        raise ValueError("assembly_precision must be float32 or float64")
    assembly_dtype = getattr(torch, assembly_precision)
    for local in replicas.values():
        if local.training or not local.has_long_range or not _is_compressed(local):
            raise ValueError(
                "joint execution requires an eval-mode compressed LR model"
            )
    require_one_hop(model, "joint execution")
    if (getattr(model, "has_multipoles", False) or getattr(model, "has_charge_envelope", False)
            or getattr(model, "zbl", None) is not None):
        raise ValueError("joint execution supports charge-only DPA4C models without ZBL or a charge envelope")
    ensure_registered()
    home, dtype = coord.device, coord.dtype
    n_atoms = coord.shape[0]
    atom_energy = torch.zeros(n_atoms, dtype=dtype, device=home)
    raw_charge = torch.zeros_like(atom_energy)
    launched = []
    coord_on = {torch.device(d): coord.to(d) for d in devices}

    for part, device in zip(parts, devices, strict=True):
        with _current_device(device):
            local = replicas[torch.device(device)]
            condition = _condition_on(local, charge_spin, device, dtype)
            graph, types, node_coord = partition_graph(
                part,
                coord_on[torch.device(device)],
                atype,
                float(local.get_rcut()),
                device,
                dtype,
                requires_grad=False,
                with_csr=True,
            )
            if not _csr_views(graph):
                raise RuntimeError(
                    "joint execution requires destination and source CSR"
                )
            graph.edge_vec = graph.edge_vec.detach().requires_grad_(True)
            with (
                local._capturing_backbone(types) as captured,
                tiled_energy_fitting(local.atomic_model),
            ):
                atomic = local.atomic_model.forward_common_atomic_graph(
                    graph,
                    types,
                    charge_spin=condition,
                )
            if not captured or captured["edge_vec"] is not graph.edge_vec:
                raise RuntimeError("joint execution lost the descriptor edge leaf")
            raw, _envelope, _contacts = charges_from_capture(local, captured, types, part.n_owned)
            launched.append(
                _Launched(part, atomic, raw, node_coord, None, graph, graph.edge_vec)
            )
            per_atom = atomic["energy"].reshape(-1).detach().to(home, dtype)
            if part.is_whole_system:
                atom_energy.copy_(per_atom)
                raw_charge.copy_(raw.detach().to(home, dtype))
            else:
                owned = part.views(home, dtype)["owned"]
                atom_energy.index_copy_(0, owned, per_atom[: part.n_owned])
                raw_charge.index_copy_(0, owned, raw.detach().to(home, dtype))

    result = _long_range_global(
        replicas[home],
        coord,
        cell,
        raw_charge,
        home,
        dtype,
        compute_virial=compute_virial,
        atype=atype if atype_device is None else atype_device,
        charge_spin=charge_spin,
        term=long_range_energy,
        charge_filter=charge_filter,
    )
    if compute_born:
        if os.environ.get("DEEPMD_LR_BEC_ASSEMBLY") == "triton":
            from deepmd_lr.nvalchemi.born_fused import compute_born_fused

            if len(launched) != 1 or not launched[0][0].is_whole_system:
                raise ValueError("fused BEC requires one whole-system partition")
            item = launched[0]
            raw, graph, leaf = item.raw, item.graph, item.cap
            result["born_charge"] = compute_born_fused(
                raw,
                leaf,
                graph,
                result["charge"],
                screening_factor(eps_inf),
                block=int(os.environ.get("DEEPMD_LR_BEC_BLOCK", "32")),
            )
        else:
            result["born_charge"], born_grads = _born_charges_partitioned(
                SimpleNamespace(home=home, dtype=dtype, n_atoms=n_atoms, hops=1),
                launched, result["charge"], eps_inf,
            )
            # Joint energy/charge VJP below does not reuse the unweighted BEC VJP.
            # Release its O(E) storage before allocating the joint edge gradient.
            del born_grads
    local_force = torch.zeros((n_atoms, 3), dtype=dtype, device=home)
    local_virial = torch.zeros((3, 3), dtype=dtype, device=home)
    for item in launched:
        part, atomic, raw, graph, leaf = item.part, item.out, item.raw, item.graph, item.cap
        with _current_device(raw.device):
            owned = part.views(home, dtype)["owned"]
            weights = result["dE_dq"][owned].to(raw.device, raw.dtype)
            energy = atomic["energy"].reshape(-1)[: part.n_owned].sum()
            (g_e,) = torch.autograd.grad(
                (energy, raw),
                leaf,
                grad_outputs=(torch.ones_like(energy), weights),
            )
            if os.environ.get("DEEPMD_LR_ASSEMBLY") == "triton_fp64":
                if assembly_precision != "float64" or graph.n_node.numel() != 1:
                    raise ValueError(
                        "experimental assembly requires one frame and FP64"
                    )
                from deepmd_lr.nvalchemi.assembly import assemble_fp64

                f, v = assemble_fp64(
                    g_e,
                    graph.edge_vec.detach(),
                    graph.edge_mask,
                    graph.destination_order,
                    graph.destination_row_ptr,
                    graph.source_order,
                    graph.source_row_ptr,
                    part.n_node,
                )
            else:
                vectors = graph.edge_vec.detach().to(assembly_dtype)
                f, _atomic_v, v, _spin = edge_force_virial(
                    g_e.to(assembly_dtype),
                    vectors,
                    graph.edge_index,
                    graph.edge_mask,
                    graph.destination_order,
                    graph.destination_row_ptr,
                    graph.source_order,
                    graph.source_row_ptr,
                    graph.n_node,
                    vectors.new_empty((0,)),
                    part.n_node,
                    False,
                )
            f = f.reshape(part.n_node, 3).detach().to(home, dtype)
            if part.is_whole_system:
                local_force.copy_(f)
            else:
                local_force.index_add_(0, part.views(home, dtype)["ids"], f)
            if compute_virial:
                v = v.reshape(3, 3).detach().to(home, dtype)
                local_virial += 0.5 * (v + v.T)

    result.update(
        energy_short_range=atom_energy.sum(),
        atom_energy_short_range=atom_energy,
        force_local=local_force,
        force=local_force + result["force_long_range"],
        execution="joint",
        assembly_precision=assembly_precision,
    )
    result["energy"] = result["energy_short_range"] + result["energy_long_range"]
    result["atom_energy"] = atom_energy + result["atom_energy_long_range"]
    if compute_virial:
        result["virial_local"] = local_virial
        result["virial"] = local_virial + result["virial_long_range"]
    result["charge"] = result["charge"] * screening_factor(eps_inf)
    return result
