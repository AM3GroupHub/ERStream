# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Resolved tile controls; no environment reads outside the legacy boundary."""
from contextlib import contextmanager
from dataclasses import dataclass
import os
from threading import RLock

NODE_TILES = (32768, 65536)
# Named cell-bin profiles carry ERStream's cell ceiling (see cell_grid.DEFAULT_MAX_NBINS).
CELL_BIN_PROFILES = {'b200': 33554432, 'rtx5090': 33554432}
_LEGACY_LOCK = RLock()
_ACTIVE = []


@dataclass(frozen=True, slots=True)
class DPA4CConfig:
    node_tile: int = 32768
    fitting_subtile: int = 16384
    hardware_profile: str | None = None
    cell_list_max_nbins: int | None = None
    cell_bin_profile: str | None = None
    cell_counter_budget_bytes: int | None = None
    toolkit_ops: str = "0.4.1"

    def __post_init__(self):
        if self.cell_bin_profile is not None:
            if self.cell_bin_profile not in CELL_BIN_PROFILES:
                raise ValueError('unknown cell-bin profile')
            selected = CELL_BIN_PROFILES[self.cell_bin_profile]
            if self.cell_list_max_nbins is not None and self.cell_list_max_nbins != selected:
                raise ValueError('cell-bin profile and explicit cap conflict')
            object.__setattr__(self, 'cell_list_max_nbins', selected)
        cap = self.cell_list_max_nbins
        if cap is not None and (type(cap) is not int or not 0 < cap < 2**31):
            raise ValueError('cell-bin cap must be positive int32')
        if self.cell_counter_budget_bytes is not None and (type(self.cell_counter_budget_bytes) is not int or self.cell_counter_budget_bytes < 0):
            raise ValueError('invalid cell-counter byte budget')
        if self.toolkit_ops not in ('0.4.1', '0.5.0'):
            raise ValueError('unknown Toolkit-Ops profile')
        if type(self.node_tile) is not int or self.node_tile not in NODE_TILES:
            raise ValueError('node_tile must be 32768 or 65536; 128K is unsupported')
        if type(self.fitting_subtile) is not int or not 0 < self.fitting_subtile <= self.node_tile:
            raise ValueError('invalid fitting_subtile')
        if self.hardware_profile not in (None, 'v100', 'h100', 'rtx5090', 'b200'):
            raise ValueError('unknown hardware profile')

    def tiles(self, nodes):
        if type(nodes) is not int or nodes < 0:
            raise ValueError('node count must be a nonnegative integer')
        return ((begin, min(self.node_tile, nodes - begin))
                for begin in range(0, nodes, self.node_tile))

    def validate_native(self, build):
        validate_tile_recipe(self, dict(node_tile=self.node_tile), build)

    def virial_workspace_nodes(self, nodes):
        if type(nodes) is not int or nodes < 0:
            raise ValueError('node count must be a nonnegative integer')
        return min(nodes, self.node_tile)


def resolve_config(config=None):
    if config is None:
        return DPA4CConfig()
    if not isinstance(config, DPA4CConfig):
        raise TypeError('expected immutable resolved DPA4CConfig')
    return config


def reference_config(profile, *, node_tile=None):
    """Tile and cell-bin settings of the DPA4C-ER reference recipe for a hardware profile."""
    # Device family never selects Water64 implicitly. The RTX 5090 STO reference
    # recipe uses 32768; B200 Water64 must be requested explicitly by its recipe.
    if profile == 'rtx5090' and node_tile not in (None, 32768):
        raise ValueError('the RTX 5090 reference config requires node_tile 32768; use an explicit config otherwise')
    return DPA4CConfig(node_tile=32768 if node_tile is None else node_tile,
                       fitting_subtile=16384, hardware_profile=profile,
                       cell_bin_profile=profile if profile in CELL_BIN_PROFILES else None)


def native_tile_limit(build):
    limit = build.get('native_tile_limit', build.get('node_tile', 32768))
    if type(limit) is not int or limit not in NODE_TILES:
        raise ValueError('unsupported native tile limit')
    if limit == 65536 and 'native_tile_limit' not in build:
        raise ValueError('64K requires an explicit compiled native tile limit')
    return limit


def validate_tile_recipe(config, recipe, build):
    config = resolve_config(config)
    if type(recipe.get('node_tile')) is not int or recipe.get('node_tile') != config.node_tile:
        raise ValueError('recipe and resolved node tile differ')
    if recipe.get('fitting_subtile', config.fitting_subtile) != config.fitting_subtile:
        raise ValueError('recipe and resolved fitting subtile differ')
    limit = native_tile_limit(build)
    if limit != config.node_tile or recipe.get('native_tile_limit', limit) != limit:
        raise ValueError('recipe/native tile limit mismatch')


@contextmanager
def legacy_fitting_tile(config):
    """Translate the fitting subtile into DeepMD's legacy DP_NODE_TILE only here.

    Serialize process-global legacy access; conflicting nested scopes refuse.
    Descriptor/reverse tiles always use explicit config, never this environment.
    """
    config = resolve_config(config)
    if not _LEGACY_LOCK.acquire(blocking=False):
        raise RuntimeError('another thread owns the DPA legacy fitting boundary')
    previous = os.environ.get('DP_NODE_TILE')
    entered = False
    try:
        if _ACTIVE and _ACTIVE[-1] != config:
            raise ValueError('conflicting nested DPA configuration')
        _ACTIVE.append(config); entered = True
        os.environ['DP_NODE_TILE'] = str(config.fitting_subtile)
        yield
    finally:
        if entered:
            _ACTIVE.pop()
            if previous is None:
                os.environ.pop('DP_NODE_TILE', None)
            else:
                os.environ['DP_NODE_TILE'] = previous
        _LEGACY_LOCK.release()


def validate_neighbor_recipe(config, recipe):
    config = resolve_config(config)
    for name in ('cell_list_max_nbins','cell_bin_profile','cell_counter_budget_bytes','toolkit_ops'):
        value = recipe.get(name, getattr(config,name))
        if value != getattr(config,name):
            raise ValueError('neighbor recipe/config mismatch: ' + name)
