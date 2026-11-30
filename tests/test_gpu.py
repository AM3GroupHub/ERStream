# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Opt-in numerical gates. These are never part of CPU qualification."""
import pytest
import torch

from erstream import build_evaluator

pytestmark = pytest.mark.gpu


def evaluate(model, atoms, **opts):
    ev = build_evaluator(model, atoms, tiles=2, **opts)
    try:
        e, f = ev(torch.as_tensor(atoms.positions, device=ev.home, dtype=torch.float64))
        return e, f.clone(), torch.as_tensor(ev.results['charge'], device=f.device).clone()
    finally:
        ev.close()


def test_tiled_vs_whole_graph(gpu_inputs, gpu_head):
    from mace_er.nvalchemi.evaluator import DistributedEvaluator
    from erstream.models import load_model
    from erstream.solvers.mesh_policy import resolve
    import numpy as np
    path, atoms = gpu_inputs
    eng, _ = load_model(path, precision='fp64', device='cuda:0', head=gpu_head)
    lookup = {int(z): i for i, z in enumerate(eng.model.atomic_numbers)}
    # The evaluator's default mesh (the checkpoint's own resolved PME mesh).
    mesh = resolve('auto', atoms.cell.array, mesh_spacing=None, model=eng.model, periodic3d=all(atoms.pbc))[0]
    ref = DistributedEvaluator(eng, np.array([lookup[int(z)] for z in atoms.numbers]), atoms.cell.array,
                               devices=['cuda:0'], pbc=atoms.pbc,
                               long_range=dict(method='pme', mesh_dimensions=mesh, spline_order=6) if all(atoms.pbc) else None,
                               total_charge=float(atoms.info.get('total_charge', 0)), compute_virial=False)
    try:
        e, f = ref(torch.as_tensor(atoms.positions, device='cuda:0', dtype=torch.float64))
        got = evaluate(path, atoms, devices=1, precision='fp64', head=gpu_head)
        assert abs(got[0] - e) / len(atoms) < 1e-8
        torch.testing.assert_close(got[1], f, atol=1e-8, rtol=1e-8)
        torch.testing.assert_close(got[2], torch.as_tensor(ref.results['charge'], device='cuda:0'), atol=1e-8, rtol=1e-8)
    finally:
        if hasattr(ref, 'close'):
            ref.close()


def test_one_vs_many(gpu_inputs, gpu_head):
    if torch.cuda.device_count() < 2:
        pytest.skip('needs two GPUs')
    path, atoms = gpu_inputs
    a, b = [evaluate(path, atoms, devices=n, precision='fp64', head=gpu_head) for n in (1, 2)]
    assert abs(a[0] - b[0]) / len(atoms) < 1e-8
    for x, y in zip(a[1:], b[1:]):
        torch.testing.assert_close(x, y, atol=1e-8, rtol=1e-8)


def test_mixed_vs_fp64(gpu_inputs, gpu_head):
    path, atoms = gpu_inputs
    runs = [[evaluate(path, atoms, devices=1, precision=p, head=gpu_head) for _ in range(2)]
            for p in ('mixed', 'fp64')]
    a, b = [r[0] for r in runs]
    # Allow ten times the measured repeat spread, with an FP64 numerical floor.
    # The energy budget includes the known systematic mixed-readout offset.
    spread_e = max(abs(r[0][0] - r[1][0]) / len(atoms) for r in runs)
    assert abs(a[0] - b[0]) / len(atoms) <= 1e-4 + 10 * spread_e
    for k in (1, 2):
        spread = max(float((r[0][k] - r[1][k]).abs().max()) for r in runs)
        torch.testing.assert_close(a[k], b[k], atol=max(1e-8, 10 * spread), rtol=1e-4)


def test_resource_probe_and_cache(gpu_inputs, tmp_path, monkeypatch, gpu_head):
    model, atoms = gpu_inputs
    monkeypatch.setenv('ERS_CACHE_DIR', str(tmp_path))
    opts = dict(devices=1, precision='fp64', cueq=False, probe_calls=3, head=gpu_head)
    probed = build_evaluator(model, atoms, planner='probe', **opts)
    try:
        assert 1 <= len(probed.plan['probe_timings']) <= 3
        assert not probed.plan['cache_hit']
        config = probed.plan['choice']
        r = torch.tensor(atoms.positions, device=probed.home)
        energy, force = probed(r)
        force = force.clone()
    finally:
        probed.close()
    explicit = build_evaluator(model, atoms, tiles=config['grid'], **opts)
    try:
        ref_energy, ref_force = explicit(r)
        assert abs(energy - ref_energy) / len(atoms) < 1e-8
        torch.testing.assert_close(force, ref_force, rtol=1e-8, atol=1e-8)
    finally:
        explicit.close()
