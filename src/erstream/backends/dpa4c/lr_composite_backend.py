# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Phase-ordered resource passes over the guarded whole-pipeline CSR executor.

Composition is an explicit candidate, not cost admission. Each combination needs
its own complete-step qualification. Physical parameters are never plan inputs.
"""
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
import importlib
from pathlib import Path

from .resources import source_file
import threading

from .lr_direct_csr_backend import DirectCsrCudaInferenceLowering, SCHEDULE as BASE_SCHEDULE
from .lr_inference_executor import UnsupportedPlan
from .lr_spatial_backend import sha

SCHEDULE = 'streamed-heads-composite-resources-v1'
SELF = 'src/erstream/backends/dpa4c/lr_composite_backend.py'
_ACTIVATION_LOCK = threading.Lock()


@dataclass(frozen=True)
class ResourcePasses:
    """Bounded, structurally applicable passes; no material-specific choices."""
    elide_node_metadata: bool = True
    initial_edge_reserve_percent: int = 5
    optional_tuning_reserve_bytes: int | None = None
    fitting_subtile_nodes: int | None = None

    def __post_init__(self):
        if type(self.elide_node_metadata) is not bool:
            raise ValueError('node metadata policy must be Boolean')
        if type(self.initial_edge_reserve_percent) is not int or self.initial_edge_reserve_percent not in (5, 15):
            raise ValueError('unqualified initial edge reserve')
        if self.optional_tuning_reserve_bytes is not None and (type(self.optional_tuning_reserve_bytes) is not int or self.optional_tuning_reserve_bytes != 134217728):
            raise ValueError('unqualified tuning reserve')
        if self.fitting_subtile_nodes is not None and (type(self.fitting_subtile_nodes) is not int or self.fitting_subtile_nodes != 16384):
            raise ValueError('unqualified fitting subtile')

    def steps(self):
        steps = []
        if self.elide_node_metadata:
            steps.append(('producer', 'dpa4clr_csr_node_liveness', 'dead_node_metadata', (), 'csr_node_liveness'))
        if self.initial_edge_reserve_percent == 5:
            steps.append(('producer', 'dpa4clr_edge_reserve', 'edge_reserve', (5,), 'edge_reserve'))
        if self.optional_tuning_reserve_bytes is not None:
            steps.append(('runtime', 'dpa4clr_tuning_budget', 'bounded_coordinate_tuning', (134217728,), 'tuning_budget'))
        if self.fitting_subtile_nodes is not None:
            steps.append(('post_activation', 'dpa4clr_fitting_subtile', 'fitting_subtiles', (16384,), 'fitting_subtile'))
        return tuple(steps)


def runtime_sources(passes):
    if passes.optional_tuning_reserve_bytes is None:
        return {}
    from .lr_tuning_budget_backend import runtime_sources as identities
    return identities()


def pass_sources(root, passes):
    names = [SELF] + ['src/erstream/backends/dpa4c/runtime_ops/' + step[1] + '.py' for step in passes.steps()]
    return {name: sha(root / name) for name in names}


def execution_contract(passes):
    """Semantic schedule and ownership facts, separate from measured cost."""
    return dict(
        phase_order=['producer', 'runtime', 'base_activation', 'post_activation'],
        passes=[dict(phase=s[0], module=s[1], entry=s[2], arguments=list(s[3])) for s in passes.steps()],
        stages=['neighbor_count_fill', 'tile_descriptor_and_heads', 'charge_constraint',
                'global_pme', 'tile_descriptor_replay_and_input_vjps', 'force_stress_bec_reduction'],
        fitting_descriptor='disjoint views donated in place; forward consumed before VJP overwrite',
        graph='global CSR indices and vectors retained; guarded growth; no periodic edge removal',
        pme='global charge/grid dependencies retained; physical mesh unchanged',
        outputs='force pointer preserved; stress and per-call BEC retained',
        concurrency='single stream; scoped process-global patches require exclusive activation',
        admission='candidate only; composed numerical and measured-cost evidence required')


class CompositeCudaInferenceLowering(DirectCsrCudaInferenceLowering):
    def _passes(self, recipe):
        if recipe.get('execution_schedule') != SCHEDULE:
            raise ValueError('composite execution schedule mismatch')
        passes = ResourcePasses(**recipe['resource_passes'])
        if recipe.get('resource_pass_source_sha256') != pass_sources(self.source_root, passes):
            raise ValueError('composite pass source changed')
        if recipe.get('resource_runtime_sha256') != runtime_sources(passes):
            raise ValueError('composite runtime source changed')
        if recipe.get('resource_execution_contract') != execution_contract(passes):
            raise ValueError('composite execution contract changed')
        return passes

    def eligible(self, workload, recipe):
        try:
            self._passes(recipe)
        except (KeyError, TypeError, ValueError) as exc:
            return str(exc)
        return super().eligible(workload, dict(recipe, execution_schedule=BASE_SCHEDULE))

    @contextmanager
    def activate(self, recipe):
        try:
            passes = self._passes(recipe)
        except (KeyError, TypeError, ValueError) as exc:
            raise UnsupportedPlan(str(exc)) from exc
        if not _ACTIVATION_LOCK.acquire(blocking=False):
            raise UnsupportedPlan('concurrent composite activation is unsupported')
        # Runtime helpers belong to this package.
        # Resolve runtime helpers through package imports.
        records = {}
        try:
            modules = {}
            for _, name, _, _, _ in passes.steps():
                module = importlib.import_module(__package__ + '.runtime_ops.' + name)
                if Path(module.__file__).resolve() != source_file(self.source_root, Path('src/erstream/backends/dpa4c/runtime_ops') / (name + '.py')):
                    raise UnsupportedPlan('unexpected resource pass module: ' + name)
                modules[name] = module
            with ExitStack() as stack:
                # Producer wrappers must exist before direct CSR generates its
                # producer. Fitting wraps the function created by base activation.
                for phase, name, entry, args, key in passes.steps():
                    if phase != 'post_activation':
                        records[key] = stack.enter_context(getattr(modules[name], entry)(*args))
                record = stack.enter_context(super().activate(dict(recipe, execution_schedule=BASE_SCHEDULE)))
                for phase, name, entry, args, key in passes.steps():
                    if phase == 'post_activation':
                        records[key] = stack.enter_context(getattr(modules[name], entry)(*args))
                record.update(records)
                record.update(recipe=dict(recipe), execution_schedule=SCHEDULE,
                              resource_execution_contract=execution_contract(passes))
                yield record
        finally:
            pass  # Package imports leave interpreter search paths unchanged.
            _ACTIVATION_LOCK.release()


def composite_resource_strategy(base_strategy, passes=ResourcePasses()):
    from .lr_strategy_catalog import NativeStrategy
    base = base_strategy.lowering
    if type(passes) is not ResourcePasses:
        raise ValueError('explicit ResourcePasses required')
    if type(base) is not DirectCsrCudaInferenceLowering or base_strategy.recipe.get('execution_schedule') != BASE_SCHEDULE:
        raise ValueError('direct CSR base required; legacy wrappers cannot be double-applied')
    identities = pass_sources(base.source_root, passes)
    recipe = dict(base_strategy.recipe, execution_schedule=SCHEDULE, resource_passes=asdict(passes),
                  resource_pass_source_sha256=identities, resource_runtime_sha256=runtime_sources(passes),
                  resource_execution_contract=execution_contract(passes))
    lowering = CompositeCudaInferenceLowering(base.evaluator, source_root=base.source_root,
        candidate=base.candidate, readout_build=base.readout_build, environment=base.environment,config=getattr(base,'config',None),
        output=base.output.with_name(base.output.name + '-composite'))
    return NativeStrategy(base_strategy.name + '-composite', lowering, recipe,
                          dict(base_strategy.source_sha256, **identities))
