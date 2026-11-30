# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Periodic Born tiles keep owners in the primary-cell frame.

Owners are partitioned by wrapped coordinates, but positions enter in the caller's raw frame. If an owner's raw
coordinates have left the cell, a raw-frame unrolled tile places it (and a duplicated halo) a lattice vector away
from the other owners: the pair-response weights P (node positions relative to the owner centroid) then scale
with the box, and the FP32 cancellation in T = G - P S grows with system size. Lattice translations of single
atoms must therefore change neither the tile geometry nor Z*.
"""
import numpy as np
import pytest
import torch
from test_model_pipeline import small_model
from test_virial import water, make  # noqa: F401


@pytest.fixture(params=[1, 2], ids=['T1', 'T2'])
def model_path(request, tmp_path):
    path = tmp_path / f'tiny-{request.param}.model'
    torch.save(small_model(num_interactions=request.param), path)
    return path


def _lattice_shifted(atoms, seed=3, reach=3):
    shifted = atoms.copy()
    n = np.random.RandomState(seed).randint(-reach, reach + 1, size=(len(atoms), 3))
    n[0] = (reach, -reach, reach)          # at least one owner far outside the cell
    shifted.positions = atoms.positions + n @ atoms.cell.array
    return shifted


def _capture_P(patch, seen):
    from erstream.core import tiles
    original = tiles.TileSet._P

    def capture(self, t, r):
        P = original(self, t, r)
        seen.append((len(t.A), float(P.detach().norm(dim=1).max())))
        return P
    patch.setattr(tiles, 'PAD_NODES', 8)
    patch.setattr(tiles, 'PAD_EDGES', 16)
    patch.setattr(tiles.TileSet, '_P', capture)


def _outputs(ev):
    return {k: torch.as_tensor(np.asarray(ev.results[k])) for k in ('born', 'force', 'charge')}


def _run(model_path, monkeypatch, precision, *geometries, **extra):
    """Evaluate the geometries in order on one evaluator; per call, the outputs and (tile nodes, max |P|)."""
    seen, results = [], []
    with monkeypatch.context() as patch:
        _capture_P(patch, seen)
        ev = make(model_path, geometries[0], precision=precision, kernels={}, compute_born=True, pair_schedule='multi_hop',
                  compute_virial=False, warmup=False, skin=2.0, solver_kwargs={'near_backend': 'cpu'}, **extra)
        try:
            for atoms in geometries:
                seen.clear()
                ev(torch.tensor(atoms.positions))
                results.append((_outputs(ev), list(seen), ev.ev.rebuilds))
        finally:
            ev.close()
    return results


def _close(a, b, precision):
    tol = dict(atol=1e-10, rtol=0) if precision == 'fp64' else dict(atol=1e-6, rtol=0)
    for key in ('born', 'force', 'charge'):
        torch.testing.assert_close(a[key], b[key], **tol)


def test_unrolled_tile_owner_images_cpu():
    """owner_images relabel owners and their halo by a lattice image; the graph is otherwise identical."""
    from erstream.core.born import unrolled_tile
    # Ring of three atoms through one periodic boundary: 0 <- 1 <- 2 <- 0 (image +1 on the last edge).
    src = torch.tensor([1, 2, 0]); dst = torch.tensor([0, 1, 2])
    nimg = torch.tensor([[0, 0, 0], [0, 0, 0], [1, 0, 0]])
    owners = torch.tensor([0, 1])
    base = unrolled_tile(owners, src, dst, nimg, 2)
    for offset in ([-2, 0, 0], [-10**6, 10**6, -10**6]):      # common offsets never narrow the key range
        moved = unrolled_tile(owners, src, dst, nimg, 2, owner_images=torch.tensor([offset, offset]))
        assert all(torch.equal(base[i], moved[i]) for i in (0, 2, 3, 4)) and base[5] == moved[5]
        assert torch.equal(moved[1], base[1] + torch.tensor(offset))
    with pytest.raises(ValueError, match='owner_images'):
        unrolled_tile(owners, src, dst, nimg, 2, owner_images=torch.zeros(3, 3, dtype=torch.int64))


@pytest.mark.parametrize('precision', ['fp64', 'mixed'])
def test_lattice_shifted_owners_keep_tiles_compact_cpu(model_path, water, monkeypatch, precision):
    (ref, ref_tiles, _), = _run(model_path, monkeypatch, precision, water)
    (out, out_tiles, _), = _run(model_path, monkeypatch, precision, _lattice_shifted(water))
    # Same unrolled tiles (no duplicated owner images in the halo) and the same compact P.
    assert [n for n, _ in out_tiles] == [n for n, _ in ref_tiles]
    assert max(p for _, p in out_tiles) <= float(np.linalg.norm(water.cell.array.sum(0)))
    for (_, a), (_, b) in zip(ref_tiles, out_tiles):
        assert abs(a - b) < 1e-9
    _close(out, ref, precision)


@pytest.mark.parametrize('precision', ['fp64', 'mixed'])
def test_lattice_shifted_owners_streamed_topology_cpu(model_path, water, monkeypatch, precision):
    """Streamed topology builds each periodic Born tile in the same owner frame as the stored path."""
    (ref, ref_tiles, _), = _run(model_path, monkeypatch, precision, water, topology='stream')
    (out, out_tiles, _), = _run(model_path, monkeypatch, precision, _lattice_shifted(water), topology='stream')
    assert [n for n, _ in out_tiles] == [n for n, _ in ref_tiles]
    assert max(p for _, p in out_tiles) <= float(np.linalg.norm(water.cell.array.sum(0)))
    _close(out, ref, precision)
    (stored, _, _), = _run(model_path, monkeypatch, precision, _lattice_shifted(water))
    _close(out, stored, precision)


def test_boundary_crossing_with_reused_topology_cpu(model_path, water, monkeypatch):
    """An owner crossing the cell face between rebuilds keeps its frame; a rebuild there gives the same Z*."""
    moved = water.copy()
    moved.positions[2, 0] -= 0.7          # H at x=0.4 leaves the cell; well inside skin/2
    (_, _, first), (reused, reused_tiles, rebuilds) = _run(model_path, monkeypatch, 'fp64', water, moved)
    assert rebuilds == first               # topology (and owner images) reused across the crossing
    (fresh, fresh_tiles, _), = _run(model_path, monkeypatch, 'fp64', moved)
    assert [n for n, _ in fresh_tiles] == [n for n, _ in reused_tiles]
    _close(reused, fresh, 'fp64')


@pytest.mark.gpu
def test_lattice_shifted_owners_mixed_born_cuda(gpu_inputs):
    """Mixed Z* vs FP64 stays within the 1e-4 e gate when raw coordinates sit several cells away."""
    from erstream import build_evaluator
    from erstream.core import tiles
    model, atoms = gpu_inputs
    if not all(atoms.pbc):
        pytest.skip('requires a periodic --structure')
    atoms = atoms.repeat((4, 4, 4)) if len(atoms) < 2000 else atoms.copy()
    atoms.info['total_charge'] = 0.0
    shifted = _lattice_shifted(atoms, reach=4)
    results, spans = {}, {}
    original = tiles.TileSet._P
    for name, geometry in (('wrapped', atoms), ('shifted', shifted)):
        for precision in ('mixed', 'fp64'):
            seen = []

            def capture(self, t, r):
                P = original(self, t, r)
                seen.append(float(P.detach().norm(dim=1).max()))
                return P
            tiles.TileSet._P = capture
            try:
                ev = build_evaluator(model, geometry, devices=[0], precision=precision, tiles=2, cueq=True,
                                     compute_born=True, warmup=False, memory_probe=False)
                try:
                    seen.clear()
                    ev(torch.as_tensor(geometry.positions, dtype=torch.float64, device='cuda:0'))
                    results[name, precision] = np.asarray(ev.results['born']).copy()
                    method = ev.plan['zstar_method']
                finally:
                    ev.close()
            finally:
                tiles.TileSet._P = original
            spans[name, precision] = max(seen, default=None)
    box = float(np.linalg.norm(atoms.cell.array.sum(0)))
    if method == 'multi_hop':  # one-hop responses do not use TileSet._P
        assert spans['shifted', 'mixed'] <= box and abs(spans['shifted', 'mixed'] - spans['wrapped', 'mixed']) < 1e-6
    else:
        assert method == 'one_hop' and not any(spans.values())
    np.testing.assert_allclose(results['shifted', 'fp64'], results['wrapped', 'fp64'], atol=1e-10, rtol=0)
    error = {k: float(np.abs(results[k, 'mixed'] - results[k, 'fp64']).max()) for k in ('wrapped', 'shifted')}
    assert error['shifted'] < 1e-4, error
    assert error['shifted'] < 2 * error['wrapped'] + 1e-6, error
