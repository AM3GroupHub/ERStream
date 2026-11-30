# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Model-structural full-BEC streaming schedule over the existing public backend.

This is an explicit candidate lowering. Numerical and cost qualification belong
to the complete activation, not to its individually qualified components.
Unknown recipes fail eligibility so the public optimizer can use its reference.
"""
from contextlib import ExitStack, contextmanager
import hashlib
import importlib
import os
from pathlib import Path

from .build import read_native_record
from .config import resolve_config, validate_tile_recipe, legacy_fitting_tile
from .lr_cuda_backend import CudaInferenceLowering
from .lr_inference_executor import UnsupportedPlan


SCHEDULE = 'streamed-heads-v1'
MODULES = (
    'dpa4clr_streamed_heads', 'dpa4clr_dual_deferred', 'dpa4clr_lr_input_views',
    'dpa4clr_charge_projection', 'dpa4clr_tile_moments', 'dpa4clr_cell_reduce',
    'dpa4clr_bounded_fft', 'dpa4clr_donated_fft', 'dpa4clr_local_virial',
    'dpa4clr_deferred_vjp', 'dpa4clr_state_readout',
)


class StreamedCudaInferenceLowering(CudaInferenceLowering):
    """Select by native ABI and model structure, never species/material names."""

    def __init__(self, *args, readout_build: Path, config=None, **kwargs):
        self.config = resolve_config(config)
        super().__init__(*args, config=self.config, **kwargs)
        self.readout_build = readout_build.resolve()
        self.readout_manifest = self.readout_build / 'build.json'
        self.readout_identity = hashlib.sha256(self.readout_manifest.read_bytes()).hexdigest()

    def eligible(self, workload, recipe):
        if recipe.get('execution_schedule') != SCHEDULE:
            return 'unsupported streamed execution schedule'
        if recipe.get('node_tile') != getattr(self, 'config', resolve_config()).node_tile or recipe.get('fft_plane_tile') != 8:
            return 'unqualified streamed resource tile'
        try:
            validate_tile_recipe(getattr(self, 'config', None), recipe, self.build)
        except (ValueError, TypeError) as exc:
            return str(exc)
        if recipe.get('readout_build_sha256') != self.readout_identity:
            return 'state readout identity mismatch'
        if recipe.get('borrow_graph_coordinates', False) not in (True, False):
            return 'invalid coordinate ownership setting'
        if not recipe.get('retire_reverse') or not recipe.get('retire_observable_cache'):
            return 'streamed schedule requires qualified lifetime retirement'
        for name in ('tile_local_energy_vjp', 'tile_local_charge_vjp',
                     'tile_local_virial', 'tile_moment_recompute'):
            if self.build.get(name) is not True:
                return 'unsupported streamed native ABI: ' + name
        if self.build.get('global_state_width') != 0:
            return 'streamed schedule requires tile-local reverse state'
        return super().eligible(workload, recipe)

    @contextmanager
    def activate(self, recipe):
        if recipe.get('execution_schedule') != SCHEDULE:
            raise UnsupportedPlan('unsupported streamed execution schedule')
        config = resolve_config(getattr(self, 'config', None))
        try:
            validate_tile_recipe(config, recipe, self.build)
        except (ValueError, TypeError) as exc:
            raise UnsupportedPlan(str(exc)) from exc
        if 'DP_NODE_TILE' in self.environment and self.environment['DP_NODE_TILE'] != str(config.fitting_subtile):
            raise UnsupportedPlan('conflicting legacy fitting tile environment')
        if hashlib.sha256(self.readout_manifest.read_bytes()).hexdigest() != self.readout_identity:
            raise UnsupportedPlan('state readout manifest changed')
        readout = read_native_record(self.readout_build)
        if readout['status'] != 'built':
            raise UnsupportedPlan('state readout is not built')
        identities = [(self.readout_build / name, digest)
                      for name, digest in readout['source_sha256'].items()]
        identities.append((Path(readout['library']), readout['library_sha256']))
        if any(hashlib.sha256(path.read_bytes()).hexdigest() != digest for path, digest in identities):
            raise UnsupportedPlan('state readout source/library changed')
        # Runtime helpers belong to this package.
        # Schedule construction precedes the base activation; it must see the
        # same qualified environment as timed execution.
        settings = dict(self.environment, DPA4CLR_RETIRE_REVERSE='1')
        with legacy_fitting_tile(config):
            previous = {name: os.environ.get(name) for name in settings}
            self.output.mkdir(parents=True, exist_ok=True)
            run = self.output / ('streamed-' + str(len(self.activations)))
            run.mkdir(exist_ok=False)
            records = {}
            try:
                os.environ.update(settings)
                # Resolve helpers without editing interpreter search paths.
                names = MODULES + (('dpa4clr_graph_input_views',) if recipe.get('borrow_graph_coordinates') else ())
                modules = {name: importlib.import_module(__package__ + '.runtime_ops.' + name) for name in names}
                for name, module in modules.items():
                    if Path(module.__file__).resolve() != Path(__file__).with_name('runtime_ops') / (name + '.py'):
                        raise UnsupportedPlan('unexpected streaming module: ' + name)
                with ExitStack() as stack:
                    if recipe.get('borrow_graph_coordinates'):
                        records['graph_views'] = stack.enter_context(
                            modules['dpa4clr_graph_input_views'].readonly_graph_coordinates(run / 'graph-inputs'))
                    # Preserve the qualified dependency order. Local descriptors
                    # feed both heads before PME; both local VJPs run afterwards.
                    records['stream'] = stack.enter_context(modules['dpa4clr_streamed_heads'].streamed_head_executor(config=config))
                    records['dual'] = stack.enter_context(modules['dpa4clr_dual_deferred'].dual_deferred_executor())
                    records['views'] = stack.enter_context(modules['dpa4clr_lr_input_views'].readonly_lr_inputs(run / 'lr-inputs'))
                    records['projection'] = stack.enter_context(modules['dpa4clr_charge_projection'].bounded_charge_projection())
                    records['moments'] = stack.enter_context(modules['dpa4clr_tile_moments'].tiled_moment_executor(run / 'moments'))
                    records['cell'] = stack.enter_context(modules['dpa4clr_cell_reduce'].bounded_cell_gradient(require_planned=True))
                    records['fft'] = stack.enter_context(modules['dpa4clr_bounded_fft'].bounded_pme_fft(recipe['fft_plane_tile']))
                    records['donation'] = stack.enter_context(modules['dpa4clr_donated_fft'].donated_pme_fft(
                        recipe['fft_plane_tile'], bounded_record=records['fft']))
                    records['local'] = stack.enter_context(modules['dpa4clr_local_virial'].local_virial_executor(config=config))
                    records['deferred'] = stack.enter_context(modules['dpa4clr_deferred_vjp'].deferred_executor(self.readout_build))
                    with super().activate(recipe) as activation:
                        activation['execution_schedule'] = SCHEDULE
                        activation['streamed_pipeline'] = records
                        yield activation
            finally:
                # Package resolution leaves interpreter search paths unchanged.
                for name, value in previous.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value
