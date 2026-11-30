# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Build whole-water droplets from equilibrated bulk/droplet seeds.

Only the explicit-density fallback uses an unrelaxed FCC lattice. Tiling uses
translations, preserves intramolecular geometry, and validates periodic seams.
Target atom counts round up to complete water molecules.
"""
import argparse
import json
import math
import warnings
from pathlib import Path

import numpy as np


def build_droplet(atoms, density=None, radius=None, seed=17):
    if density is None:
        raise ValueError('lattice fallback requires an explicit density; use an equilibrated seed when available')
    warnings.warn('UNRELAXED LATTICE: explicit density is not an equilibrium density. Equilibrate before dynamics.', UserWarning, stacklevel=2)
    if atoms < 3 or not math.isfinite(density) or density <= 0:
        raise ValueError('atoms >= 3 and positive finite density required')
    molecules = math.ceil(atoms / 3)
    # density g/cm^3 -> molecules/A^3; FCC has four molecules per cell.
    number_density = density * 0.602214076 / 18.01528
    side = (4 / number_density) ** (1 / 3)
    if side / math.sqrt(2) - 2 * 0.9572 < 0.8:
        raise ValueError('density leaves less than 0.8 A guaranteed intermolecular clearance')
    physical_radius = (3 * molecules / (4 * math.pi * number_density)) ** (1 / 3)
    extent = physical_radius + 2 * side
    axis = np.arange(-math.ceil(extent / side), math.ceil(extent / side) + 1)
    lattice = np.stack(np.meshgrid(axis, axis, axis, indexing='ij'), -1).reshape(-1, 3)
    basis = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    oxy = ((lattice[:, None] + basis) * side).reshape(-1, 3)
    radii2 = (oxy * oxy).sum(1)
    keep = np.argpartition(radii2, molecules - 1)[:molecules]
    keep = keep[np.argsort(radii2[keep], kind='stable')]
    oxy = oxy[keep]
    max_radius = float(np.linalg.norm(oxy, axis=1).max())
    if radius is not None and (not math.isfinite(radius) or radius < max_radius):
        raise ValueError(f'radius must contain the density-selected oxygen sphere ({max_radius:.6f} A)')
    rng = np.random.default_rng(seed)
    # Uniform orientations from normalized Gaussian quaternions.
    quat = rng.normal(size=(molecules, 4)); quat /= np.linalg.norm(quat, axis=1)[:, None]
    w, x, y, z = quat.T
    rot = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                    [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                    [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]).transpose(2, 0, 1)
    angle = math.radians(104.52)
    water = np.array([[0., 0, 0], [0.9572, 0, 0], [0.9572*math.cos(angle), 0.9572*math.sin(angle), 0]])
    positions = (np.einsum('nij,kj->nki', rot, water) + oxy[:, None]).reshape(-1, 3)
    return dict(numbers=np.tile([8, 1, 1], molecules), positions=positions,
                cell=np.zeros((3, 3)), pbc=np.zeros(3, dtype=bool), total_charge=np.array(0.),
                density_g_cm3=np.array(density), radius_A=np.array(radius or physical_radius),
                oxygen_radius_A=np.array(max_radius), seed=np.array(seed), target_atoms=np.array(atoms))



def read_seed(path):
    from ase import Atoms
    from ase.io import read
    if Path(path).suffix.lower() == '.npz':
        with np.load(path, allow_pickle=False) as z:
            return Atoms(numbers=z['numbers'], positions=z['positions'],
                         cell=z['cell'] if 'cell' in z else None, pbc=z['pbc'] if 'pbc' in z else False)
    return read(path)


def water_molecules(atoms):
    """Recover OHH groups by nearest oxygen; unwrap H around its oxygen."""
    from scipy.spatial import cKDTree
    from ase.geometry import find_mic
    oxygen = atoms.positions[atoms.numbers == 8]
    hydrogen = atoms.positions[atoms.numbers == 1]
    if len(oxygen) * 2 != len(hydrogen) or len(atoms) != 3 * len(oxygen):
        raise ValueError('seed must contain water molecules only')
    periodic = bool(np.all(atoms.pbc))
    if np.any(atoms.pbc) != periodic:
        raise ValueError('partial periodicity is unsupported')
    lengths = atoms.cell.lengths()
    if periodic and not np.allclose(atoms.cell.array, np.diag(lengths)):
        raise ValueError('bulk seed requires an orthorhombic cell')
    o = oxygen % lengths if periodic else oxygen.copy()
    h = hydrogen % lengths if periodic else hydrogen
    distances, owners = cKDTree(o, boxsize=lengths if periodic else None).query(h)
    if np.any(distances > 1.3) or not np.all(np.bincount(owners, minlength=len(o)) == 2):
        raise ValueError('cannot identify unique intact water molecules (two H within 1.3 A of each O)')
    hs = h[np.argsort(owners, kind='stable')].reshape(-1, 2, 3)
    delta = hs - o[:, None]
    if periodic:
        delta = find_mic(delta.reshape(-1, 3), atoms.cell, pbc=True)[0].reshape(-1, 2, 3)
    return np.concatenate((o[:, None], o[:, None] + delta), axis=1)


def tile_seed(atoms, seed_atoms, kind, *, min_oo=2.0, min_any=.8):
    """Tile a whole-water bulk motif, cleaning droplet-core seams once.

    No tile is rotated or rescaled. A bulk seed is already periodic. A droplet
    contributes an inscribed central cube as in the historical R40 builder.
    Reject density-changing seam losses instead of silently compressing waters.
    """
    from scipy.spatial import cKDTree
    if atoms < 3 or kind not in ('bulk', 'droplet') or not all(math.isfinite(x) and x > 0 for x in (min_oo, min_any)):
        raise ValueError('positive target/distances and bulk/droplet seed kind required')
    mol = water_molecules(seed_atoms)
    if kind == 'bulk':
        if not np.all(seed_atoms.pbc):
            raise ValueError('bulk seed must have a periodic cell')
        lengths = seed_atoms.cell.lengths()
        mol -= lengths[None, None] / 2
    else:
        if np.any(seed_atoms.pbc):
            raise ValueError('droplet seed must be open boundary')
        mol -= mol[:, 0].mean(0)
        radii = np.linalg.norm(mol[:, 0], axis=1)
        radius = (np.quantile(radii, .8) / .8**(1/3) if len(mol) >= 100 else radii.max())
        lengths = np.full(3, 2 * radius / np.sqrt(3) * .98)
        mol = mol[(np.abs(mol[:, 0]) < lengths / 2).all(1)]
    if not len(mol) or np.min(lengths) <= 2 * max(min_oo, min_any):
        raise ValueError('seed core is too small to tile safely')
    original_count = len(mol)
    # Periodic seam checks guarantee the same clearance for any number of
    # translated copies; no target-sized all-atom tree is needed.
    o = (mol[:, 0] + lengths / 2) % lengths
    pairs = list(cKDTree(o, boxsize=lengths).query_pairs(min_oo))
    pos = (mol.reshape(-1, 3) + lengths / 2) % lengths
    atomic_pairs = cKDTree(pos, boxsize=lengths).query_pairs(min_any, output_type='ndarray')
    pairs += [(int(a // 3), int(b // 3)) for a, b in atomic_pairs if a // 3 != b // 3]
    adjacency = [[] for _ in mol]
    for a, b in pairs:
        adjacency[a].append(b); adjacency[b].append(a)
    keep = np.ones(len(mol), dtype=bool)
    for i in np.argsort(np.linalg.norm(mol[:, 0], axis=1), kind='stable'):
        if keep[i]:
            for j in adjacency[i]:
                if j != i:
                    keep[j] = False
    removed = int((~keep).sum())
    if kind == 'bulk' and removed:
        raise ValueError('bulk seed has periodic overlaps; equilibrate/repair the seed first')
    if removed / original_count > .01:
        raise ValueError(f'seam cleanup removes {removed}/{original_count} waters (>1% density loss); use an equilibrated bulk seed')
    mol = mol[keep]
    number_density = len(mol) / np.prod(lengths)
    target = math.ceil(atoms / 3)
    radius = (3 * target / (4 * math.pi * number_density)) ** (1 / 3)
    # Include every translated cube intersecting the selecting sphere. Increase
    # radius if finite shell fluctuations leave fewer than the target count.
    while True:
        extent = np.ceil((radius + np.linalg.norm(lengths) / 2) / lengths).astype(int)
        blocks = []
        for i in range(-extent[0], extent[0] + 1):
            for j in range(-extent[1], extent[1] + 1):
                for k in range(-extent[2], extent[2] + 1):
                    block = mol + np.array([i, j, k]) * lengths
                    selected = np.linalg.norm(block[:, 0], axis=1) <= radius
                    if selected.any():
                        blocks.append(block[selected])
        big = np.concatenate(blocks) if blocks else np.empty((0, 3, 3))
        if len(big) >= target:
            break
        radius *= 1.05
    radii2 = np.square(big[:, 0]).sum(1)
    selection = np.argpartition(radii2, target - 1)[:target]
    selection = selection[np.argsort(radii2[selection], kind='stable')]
    result = big[selection]
    return dict(numbers=np.tile([8, 1, 1], target), positions=result.reshape(-1, 3),
                cell=np.zeros((3, 3)), pbc=np.zeros(3, dtype=bool), total_charge=np.array(0.),
                density_g_cm3=np.array(number_density * 18.01528 / .602214076),
                seed_density_g_cm3=np.array(original_count / np.prod(lengths) * 18.01528 / .602214076),
                radius_A=np.array((3 * target / (4 * math.pi * number_density)) ** (1 / 3)),
                oxygen_radius_A=np.array(np.linalg.norm(result[:, 0], axis=1).max()),
                seam_removed_molecules=np.array(removed), target_atoms=np.array(atoms),
                construction=np.array('equilibrated-seed-translation'), seed_kind=np.array(kind))

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--atoms', type=int, required=True)
    parser.add_argument('--density', type=float, help='required for lattice fallback; never inferred as 1.0')
    parser.add_argument('--input', type=Path, help='equilibrated water seed (NPZ/extxyz)')
    parser.add_argument('--seed-kind', choices=['bulk', 'droplet'], help='bulk requires a periodic orthorhombic cell')
    parser.add_argument('--min-oo', type=float, default=2.0)
    parser.add_argument('--min-interatomic', type=float, default=.8)
    parser.add_argument('--radius', type=float, help='optional containing oxygen radius in A')
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.input:
        if not args.seed_kind or args.density is not None or args.radius is not None:
            parser.error('seed building requires --seed-kind and does not accept --density or --radius')
        data = tile_seed(args.atoms, read_seed(args.input), args.seed_kind, min_oo=args.min_oo, min_any=args.min_interatomic)
        if int(data['seam_removed_molecules']):
            warnings.warn('TILED SEED: seam waters were removed; anneal the constructed interfaces before production dynamics.', UserWarning)
    else:
        if args.density is None:
            parser.error('provide --input and --seed-kind, or explicitly choose --density for an unrelaxed lattice')
        data = build_droplet(args.atoms, args.density, args.radius, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **data)
    print(json.dumps(dict(atoms=len(data['numbers']), oxygen_radius_A=float(data['oxygen_radius_A']),
                          output=str(args.output))))


if __name__ == '__main__':
    main()
