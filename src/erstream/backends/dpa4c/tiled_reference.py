# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Memory-bounded DPA reference evaluation: sequential spatial tiles on one device.

The whole-system reference keeps one autograd graph for every atom across the
global PME solve, so its memory grows with N (about 1.2 MB/atom for the FP64
water model). DPA4C is one-hop, so raw charges and short-range energies are
local to an owned atom and its ``rcut`` halo. This evaluator runs the
spatial-rank decomposition one tile at a time on one GPU:

1. forward each tile, keep only owned energies and raw charges (O(N) vectors),
   then release the tile's graph and neighbour-list buffers;
2. one global PME solve on the assembled raw charges gives ``dE/dq``;
3. recompute each tile's forward and immediately run its reverse: forces,
   virial and the nine-component pair BEC, scatter-added into O(N) outputs.

Peak memory is one tile's graph plus O(N) outputs and the PME mesh; the cost
is a second forward. Arithmetic per edge and per atom is the reference
arithmetic; only summation order across tiles differs (FP64 round-off).
"""
import numpy as np
import torch

from .halo_tiles import partition_grid, tile_grid
from .multigpu import LocalPartition, SpatialRanks, _host


class TiledReference(SpatialRanks):
    """Single-device sequential tiles with a recomputed reverse pass.

    ``cfg`` is the spatial-rank configuration plus ``tile_atoms``, the target
    number of owned atoms per tile. No worker processes are started.
    """
    def __init__(self, model, atype, cell, cfg):
        tile = cfg.get('tile_atoms')
        if type(tile) is not int or tile < 1:
            raise ValueError('DPA tiled reference requires a positive integer tile_atoms')
        if cfg.get('settings', {}).get('compress', 0.01) is not False:
            raise ValueError('DPA tiled reference requires compress=false (uncompressed reference arithmetic)')
        self.tile_atoms = tile
        home = next(model.parameters()).device
        factory = lambda rank, config: LocalPartition(model, home, config['atype'], config['charge_spin'],
                                                      device_outputs=True)
        super().__init__(model, atype, cell, dict(cfg, devices=[str(home)]), local_factory=factory)
        self.tiles, self.grid = 0, None

    def _topology(self, coord):
        if self._reference is not None and np.linalg.norm(coord - self._reference, axis=1).max() * 2 < self.skin:
            return
        # Linear-time tiles: the pinned partitioner scans every atom and image
        # once per partition, O(N x tiles), which is fine for a few ranks and
        # quadratic for tiles of fixed size (see halo_tiles).
        rcut = float(self.model.get_rcut())
        self.grid = tile_grid(coord, self.cell, rcut, self.skin, self.tile_atoms)
        self._parts = partition_grid(coord, self.cell, rcut, self.grid, skin=self.skin)
        owners = np.concatenate([p.owned for p in self._parts])
        if not np.array_equal(np.sort(owners), np.arange(len(coord))):
            raise RuntimeError('DPA tiles must own every atom exactly once')
        self.tiles = len(self._parts)
        self._reference = coord.copy()
        self.rebuilds += 1

    @staticmethod
    def _release(part):
        # Drop the tile's cached device views and neighbour list, so only one
        # tile's buffers are ever resident. They are rebuilt on the next use.
        part._views.clear()

    def _evaluate(self, positions):
        coord = np.asarray(_host(positions) if isinstance(positions, torch.Tensor) else positions, dtype=np.float64)
        n, dev, dt = len(self.atype), self.home, torch.float64
        if coord.shape != (n, 3) or not np.isfinite(coord).all():
            raise ValueError('positions must be finite N x 3 coordinates')
        self._topology(coord)
        virial, born = self.compute_virial, self.compute_born
        coord_t = torch.as_tensor(coord, device=dev, dtype=dt)
        energy = torch.zeros(n, device=dev, dtype=dt)
        raw = torch.zeros_like(energy)
        # Pass 1: owned energies and raw charges only.
        for part in self._parts:
            try:
                item = self.local.forward(part, coord_t, False)
                owned = part.views(dev, dt)['owned']
                energy[owned] = item['energy']
                raw[owned] = item['raw']
                del item
            finally:
                self.local.launched = None
                self._release(part)
        lr = self.d._long_range_global(self.model, coord_t, self.cell, raw, dev, dt,
            compute_virial=virial, atype=self.atype, charge_spin=self.charge_spin, term=self.term)
        dq = lr['dE_dq'].detach()
        force = torch.zeros((n, 3), device=dev, dtype=dt)
        v = torch.zeros((3, 3), device=dev, dtype=dt)
        z = torch.zeros((n, 3, 3), device=dev, dtype=dt) if born else None
        # Pass 2: recompute each tile, then its charge-response reverse at once.
        for part in self._parts:
            try:
                item = self.local.forward(part, coord_t, virial)
                ids = part.views(dev, dt)['ids']
                force.index_add_(0, ids, item['force'])
                if virial:
                    v += item['virial']
                del item
                # Node-frame outputs (owned then ghost), scattered onto atoms:
                # nothing per tile is sized by the system.
                back = self.local.reverse(dq, born, virial)
                force.index_add_(0, ids, back['force'])
                if born:
                    z.index_add_(0, ids, back['born'])
                if virial:
                    v += back['virial']
                del back
            finally:
                self.local.launched = None
                self._release(part)
        return self._assemble(energy, raw, force, v, z, lr, virial, born)

    def _summary(self):
        return dict(ranks=1, tiles=self.tiles, tile_grid=list(self.grid), tile_atoms=self.tile_atoms, pme='global',
                    passes=2, rebuilds=self.rebuilds)
