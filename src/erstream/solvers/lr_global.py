# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Global long-range step (charge projection, reciprocal-space term, gradients) for one periodic system.

Same contract and results as mace_er.nvalchemi.driver._long_range_global including the optional symmetric virial. The single-system charge
projection q = q_raw + (Q - sum(q_raw)) / N is written with plain reductions: mace_er's batched form indexes a per-graph
shift with the atom-to-graph map, and the backward of that index with every atom in graph 0 serializes 10^6-10^7
duplicate accumulations (about 0.5 s for 4.8 million atoms on a B200). Stage times are kept in ev._lr_times when
ERS_PME_PROFILE=1.
"""
import os
import time

import torch


def long_range_global(coord, cell, raw_charge, device, dtype, *, total_charge=0.0, term, charge_filter=None, ev=None, compute_virial=False):
    prof = os.environ.get('ERS_PME_PROFILE') == '1'
    times = {}

    def tick(name, t=[time.perf_counter()]):
        if prof:
            torch.cuda.synchronize(device); now = time.perf_counter(); times[name] = round(now - t[0], 4); t[0] = now

    tick('start')
    n = coord.shape[0]
    # Fresh autograd leaves that share the callers' storage (no per-atom copies); neither array is modified
    # before the gradients below are taken.
    coord_t = coord.detach().reshape(1, n, 3).requires_grad_(True)
    cell_t = torch.as_tensor(cell, dtype=dtype, device=device).reshape(1, 3, 3)
    charge_t = raw_charge.detach().to(torch.float64).reshape(n).requires_grad_(True)
    q_total = torch.full((1,), float(total_charge), dtype=dtype, device=device)
    tick('inputs')
    charge = charge_t + (q_total[0] - charge_t.sum()) / n
    if charge_filter is not None:
        from mace_er.fitting.charge import filter_charges
        batch = torch.zeros(n, dtype=torch.int64, device=device)
        charge = filter_charges(charge, batch, q_total, 1, charge_filter)
    tick('project')
    eps = None
    if compute_virial:
        eps = torch.zeros(3, 3, dtype=dtype, device=device, requires_grad=True)
        strain = torch.eye(3, dtype=dtype, device=device) + 0.5 * (eps + eps.T)
        atom_energy = term(coord_t @ strain, charge.reshape(1, n), cell_t @ strain)
    else:
        atom_energy = term(coord_t, charge.reshape(1, n), cell_t)
    total = atom_energy.sum()
    tick('term_forward')
    grads = torch.autograd.grad(total, [coord_t, charge_t] + ([eps] if compute_virial else []))
    g_coord, g_charge = grads[:2]
    tick('autograd')
    out = {"charge": charge.detach(), "energy_long_range": total.detach(),
           "atom_energy_long_range": atom_energy.reshape(-1).detach(),
           "force_long_range": g_coord.reshape(n, 3).detach().neg_(), "dE_dq": g_charge.reshape(-1).detach()}
    if compute_virial:
        out['virial_long_range'] = -grads[2].detach()
    tick('outputs')
    if ev is not None:
        ev._lr_times = times
    return out
