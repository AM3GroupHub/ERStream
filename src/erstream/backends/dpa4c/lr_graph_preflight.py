# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Actual canonical graph sizing before model evaluation; no cost extrapolation."""
from dataclasses import replace
import hashlib

from .lr_inference_executor import _DISPATCH_LOCK, UnsupportedPlan


def prepare_runtime_key(provider, backend, positions, *, recipe, source_sha256):
    """Prime one cold input using source-verified graph construction only.

    The temporary producer lives under exclusive dispatch and is discarded before
    returning. Model evaluation, forces and observable caches are not touched.
    The provider may use the measured key once for this exact coordinate input;
    unknown costs still fall back through ordinary cache selection.
    """
    if not _DISPATCH_LOCK.acquire(blocking=False):
        raise RuntimeError('inference dispatch is owned by another session')
    ev=backend.evaluator
    pointer=ev.forces.data_ptr();calls=ev.calls
    try:
        if ev._partitions is not None or ev._probe_pending or not ev._whole_system:
            raise UnsupportedPlan('preflight requires a cold whole-system graph with fixed skin')
        if not source_sha256:
            raise UnsupportedPlan('graph preflight requires source identities')
        for name,expected in source_sha256.items():
            path=(backend.source_root/name).resolve()
            if (not path.is_relative_to(backend.source_root) or not path.is_file()
                    or hashlib.sha256(path.read_bytes()).hexdigest()!=expected):
                raise UnsupportedPlan('preflight source identity mismatch: '+name)
        initial=provider(positions)
        reason=backend.eligible(replace(initial,graph_layout='canonical-int32'),recipe)
        if reason:raise UnsupportedPlan(reason)
        import torch
        from deepmd_lr.nvalchemi import driver
        from deepmd_lr.nvalchemi.nlist import STATUS_MATRIX_OVERFLOW,STATUS_EDGE_OVERFLOW
        from deepmd_lr.nvalchemi.evaluator import MAX_LIST_GROWTHS
        tracked=torch.as_tensor(positions,dtype=torch.float64,device=ev.home).detach()
        if tuple(tracked.shape)!=(ev.n_atoms,3) or not torch.isfinite(tracked).all():
            raise ValueError('preflight requires finite N x 3 coordinates')
        with backend.activate(recipe):
            ev._rebuild(tracked)
            part=ev._partitions[0]
            views=part.views(ev.home,torch.float64)
            nlist=driver.GpuNeighborList(part.n_node,float(ev.model.get_rcut()),ev.home,
                cell=views['cell'],pbc=part.periodic,float64_vectors=False)
            part.store_neighbor_list(ev.home,nlist)
            for _ in range(MAX_LIST_GROWTHS):
                nlist.search(tracked)
                flags=nlist.status.tolist()
                if not (flags[STATUS_MATRIX_OVERFLOW] or flags[STATUS_EDGE_OVERFLOW]):break
                nlist.grow()
            else:raise RuntimeError('neighbor preflight growth limit exceeded')
            key=provider(positions)
            details=dict(provider.last_details)
            receipt=dict(edge_slots=int(nlist.capacity),effective_edges=int(nlist.n_real),
                max_neighbors=int(nlist.max_neighbors),workload_sha256=key.digest(),
                scope='Actual graph sizing only; no model evaluation or capacity admission',
                source_sha256=dict(source_sha256))
        assert ev.calls==calls and ev.forces.data_ptr()==pointer and ev._partitions is None
        provider.prime_prepared_key(positions,key,details)
        return receipt
    finally:
        _DISPATCH_LOCK.release()
