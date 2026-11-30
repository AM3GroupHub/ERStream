# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Neighbour-list solute diagnostics; storage scales with the solute and its bonds."""
import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from ase.neighborlist import neighbor_list


class SoluteDiagnostics:
    def __init__(self, atoms, indices, *, names=None, residue_ids=None, reference=None):
        self.indices = np.asarray(indices, dtype=int)
        if self.indices.ndim != 1 or not len(self.indices) or (self.indices < 0).any() or (self.indices >= len(atoms)).any():
            raise ValueError('invalid solute indices')
        self.cell = atoms.cell.array.copy()
        self.inv = np.linalg.inv(self.cell) if all(atoms.pbc) else None
        self.numbers = atoms.numbers[self.indices]
        self.resids = None if residue_ids is None else np.asarray(residue_ids, dtype=int)[self.indices]
        self.backbone = np.arange(len(self.indices)) if names is None else np.flatnonzero(
            np.isin(np.asarray(names)[self.indices], ['N', 'CA', 'C']))
        if not len(self.backbone):
            self.backbone = np.arange(len(self.indices))
        self.reference = self.unwrap(atoms.positions if reference is None else reference)
        i, j, d = neighbor_list('ijd', self.solute(atoms.positions), 1.25 * covalent_radii[self.numbers])
        keep = i < j
        self.bi, self.bj, self.b0 = i[keep], j[keep], d[keep]

    def minimg(self, d):
        if self.inv is None:
            return d
        f = d @ self.inv
        return (f - np.rint(f)) @ self.cell

    def unwrap(self, positions):
        q = positions[self.indices]
        return q[0] + self.minimg(q - q[0])

    def solute(self, positions):
        return Atoms(numbers=self.numbers, positions=self.unwrap(positions), pbc=False)

    def __call__(self, positions):
        q = self.unwrap(positions)
        a, b = q[self.backbone].copy(), self.reference[self.backbone].copy()
        a -= a.mean(0); b -= b.mean(0)
        u, _, vt = np.linalg.svd(a.T @ b)
        rot = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
        row = dict(backbone_RMSD_A=float(np.sqrt(np.mean(np.sum((a @ rot - b) ** 2, axis=1)))),
                   Rg_A=float(np.sqrt(np.mean(np.sum((q - q.mean(0)) ** 2, axis=1)))))
        stretch = np.linalg.norm(self.minimg(q[self.bi] - q[self.bj]), axis=1) / self.b0
        row.update(max_bond_stretch=float(stretch.max()) if len(stretch) else 1.0,
                   broken_bonds=int((stretch > 1.4).sum()))
        s = self.solute(positions)
        i, j, d = neighbor_list('ijD', s, 3.5)
        acc = np.isin(self.numbers[i], [7, 8]) & (self.numbers[j] == 8)
        if self.resids is not None:
            acc &= np.abs(self.resids[i] - self.resids[j]) >= 2
        hi, hj, hd = neighbor_list('ijD', s, 1.25)
        hmap = {}
        for x, y, v in zip(hi, hj, hd):
            if self.numbers[y] == 1 and self.numbers[x] in (7, 8):
                hmap.setdefault(x, []).append(v)
        n = 0
        for x, v in zip(i[acc], d[acc]):
            for hv in hmap.get(x, []):
                ha, dh = v - hv, -hv
                if (ha @ dh) / (np.linalg.norm(ha) * np.linalg.norm(dh) + 1e-12) < np.cos(np.deg2rad(150)):
                    n += 1
        row['hbonds'] = n
        return row
