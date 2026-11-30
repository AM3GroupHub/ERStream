# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Project-owned exact per-graph scheduling of the existing isolated erf term.

Keep this module importable with checkpoints. No energy formula or self term changes.
"""
import torch
from mace_er.lr.term import IsolatedLongRangeEnergy
from mace_er.lr.reference.ewald_torch import isolated_erf_energy_per_atom
from mace_er.units import COULOMB_CONSTANT_EV_A

class PerGraphIsolatedEnergy(IsolatedLongRangeEnergy):
    def forward(self, positions, charges, cell=None, batch=None, pbc=None, graph_mask=None, num_graphs=None):
        if positions.ndim!=2 or positions.shape[1]!=3 or charges.shape!=(len(positions),):
            raise ValueError('Expected positions[N,3], charges[N]')
        if pbc is not None and bool(pbc.any()):raise ValueError('Per-graph isolated term refuses periodic graphs')
        if batch is None:batch=torch.zeros(len(positions),dtype=torch.long,device=positions.device)
        batch=batch.to(device=positions.device,dtype=torch.long)
        if batch.shape!=(len(positions),) or bool((batch<0).any()):raise ValueError('Invalid batch')
        q=charges
        if graph_mask is not None:q=q*graph_mask.to(device=q.device,dtype=torch.bool)[batch].to(q.dtype)
        out=torch.zeros_like(q)
        for gid in torch.unique(batch).detach().cpu().tolist():
            ids=torch.where(batch==gid)[0]
            if len(ids)>self.max_isolated_atoms:raise ValueError('One graph exceeds isolated atom limit')
            energy=isolated_erf_energy_per_atom(positions[ids],q[ids],self.alpha)
            out=out.index_add(0,ids,energy)
        return out*COULOMB_CONSTANT_EV_A
