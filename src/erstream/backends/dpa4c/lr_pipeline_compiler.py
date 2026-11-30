# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Whole-pipeline compiler entry point over source-guarded inference lowerings.

Compilation constructs a bounded structural menu and its ownership manifest.
It neither assigns predicted costs nor changes model/PME parameters. Execution
uses the existing exact-workload measured cache and persistent resolved session.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

from .lr_direct_csr_backend import direct_csr_strategy
from .lr_graph_memory_catalog import generate_graph_memory_strategies, POLICIES
from .lr_graph_resource_catalog import generate_graph_resource_strategies, GraphStoragePlan
from .lr_lowering_registry import CudaLoweringRegistry
from .lr_periodic_packet_catalog import generate_periodic_geometry_strategies
from .lr_pme_resource_catalog import generate_pme_resource_strategies, PmeLifetimePlan
from .lr_resolved_executor import ResolvedInferenceOptimizer
from .lr_spatial_backend import sha
from .lr_strategy_catalog import generate_native_strategies

SOURCE = 'src/erstream/backends/dpa4c/lr_pipeline_compiler.py'


@dataclass(frozen=True)
class PipelineStage:
    name: str
    reads: tuple[str, ...]
    produces: tuple[str, ...]
    execution: str


STAGES = (
    PipelineStage('neighbors', ('positions', 'cell', 'types', 'physical_settings'),
                  ('csr', 'source_ids', 'periodic_images'), 'global graph; single stream'),
    PipelineStage('head_forward', ('csr', 'source_ids', 'periodic_images', 'positions', 'cell', 'types', 'weights'),
                  ('atomic_energy', 'raw_charge'), 'bounded descriptor/head tiles; release local state'),
    PipelineStage('charge_constraint', ('raw_charge', 'physical_settings'),
                  ('charge', 'charge_projection_state'), 'global; preserve projection/filter derivatives'),
    PipelineStage('pme', ('charge', 'positions', 'cell', 'physical_settings'),
                  ('lr_energy', 'lr_force', 'lr_virial', 'dE_dq'), 'global spread/FFT/gather and charge VJP'),
    PipelineStage('paired_reverse', ('csr', 'source_ids', 'periodic_images', 'positions', 'cell', 'types',
                  'weights', 'atomic_energy', 'dE_dq', 'charge_projection_state'),
                  ('local_force', 'born_response', 'local_virial'),
                  'regenerate descriptor/state; charge input-VJP before feature donation to energy input-VJP'),
    PipelineStage('observables', ('atomic_energy', 'charge', 'positions', 'physical_settings', 'lr_energy',
                  'lr_force', 'lr_virial', 'local_force', 'born_response', 'local_virial'),
                  ('energy', 'force', 'stress', 'bec'), 'FP64 final assembly; caller-owned results'),
)
EXTERNALS = ('positions', 'cell', 'types', 'physical_settings', 'weights')


def pipeline_ownership_manifest():
    """Derive last readers from the supported streamed dependency graph.

    This manifest documents actual guarded passes. It is not an allocator,
    an arbitrary-IR scheduling solver or a quantitative OOM predictor.
    Local tile lifetimes are explicit because phase-level last-use alone cannot
    justify donating features before the charge input-VJP has completed.
    """
    owners = {name: 'caller/model' for name in EXTERNALS}
    last_read = {}
    for stage in STAGES:
        if any(name not in owners for name in stage.reads):
            raise ValueError('pipeline read precedes producer: '+stage.name)
        for name in stage.reads:
            last_read[name] = stage.name
        for name in stage.produces:
            if name in owners:
                raise ValueError('multiple pipeline buffer producers: '+name)
            owners[name] = stage.name
    retained = {name: dict(producer=owner, last_reader=last_read.get(name, 'caller'),
                          ownership='caller/model borrowed' if name in EXTERNALS else
                          ('caller-owned observable' if owner == 'observables' else 'executor-owned'))
                for name, owner in owners.items()}
    tiles = dict(
        geometry=dict(shape='degree_bound * node_tile * 3', dtype='float32',
            lifetime='last native descriptor/reverse reader in current tile', reuse='same-stream workspace'),
        forward_features=dict(shape='node_tile * descriptor_width', dtype='float32',
            lifetime='both scalar head forward calls', reuse='release before PME'),
        reverse_features=dict(shape='node_tile * descriptor_width', dtype='float32',
            lifetime='charge input-VJP before energy input-VJP overwrites owned feature tile',
            reuse='explicit feature donation; paired reverse reads energy cotangent afterwards'),
        born_input_vjp=dict(shape='node_tile * descriptor_width', dtype='float32',
            lifetime='paired reverse for the same tile', reuse='must not alias reverse features'),
        reverse_moments=dict(shape='node_tile * (moment_width + 2)', dtype='float32',
            lifetime='paired reverse for the same tile', reuse='regenerated after PME; no full node state'),
        fitting_hidden=dict(shape='fitting_subtile * hidden_width', dtype='float32',
            lifetime='fitting forward/input-VJP', reuse='bounded fitting workspace'),
        virial_partial=dict(shape='node_tile * 9', dtype='float64',
            lifetime='FP64 sum into 3x3 accumulator', reuse='retire before next tile'),
        fft_workspace=dict(shape='native physical mesh and cuFFT-selected workspace', dtype='library-defined',
            lifetime='FFT plan and qualified transform phase', reuse='only through guarded PME arena/lifetime passes'))
    return dict(stages=[asdict(stage) for stage in STAGES], buffers=retained, local_tiles=tiles,
        barriers=['all constrained charges precede global PME',
                  'global dE/dq precedes weighted paired reverse',
                  'charge input-VJP completes before energy input-VJP feature donation'],
        scope='Supported single-stream streamed ABI. Shape symbols are model-derived at lowering; '
              'opaque FFT and external allocations require measured device peaks. No generic solver or memory estimate.')


@dataclass(frozen=True)
class PipelineCompileBudget:
    memory_policies: tuple[str, ...] = POLICIES
    max_native_artifacts: int = 4
    max_candidates: int = 12

    def validate(self, native_count):
        for number in (self.max_native_artifacts, self.max_candidates):
            if type(number) is not int or number < 1:
                raise ValueError('positive integer compiler budgets required')
        if not 1 <= native_count <= self.max_native_artifacts:
            raise ValueError('native artifact compiler budget exceeded')
        policies = tuple(self.memory_policies)
        if not policies or len(set(policies)) != len(policies) or any(p not in POLICIES for p in policies):
            raise ValueError('nonempty unique supported graph-memory policies required')
        if native_count * len(policies) > self.max_candidates:
            raise ValueError('whole-pipeline compiler candidate budget exceeded')


def analyze_model_structure(evaluator):
    """Read structural metadata without evaluating a head or altering physics.

    Native/backend guards remain the authority for eligibility. Species names
    are deliberately absent; parameter counts/dtypes describe storage, not a
    proposed precision conversion or a scientific accuracy judgement.
    """
    model = evaluator.model
    atomic = model.atomic_model
    descriptor = atomic.descriptor
    fit = atomic.fitting_net
    parameters = list(model.parameters())
    storage = {}
    for parameter in parameters:
        dtype = str(parameter.dtype)
        storage[dtype] = storage.get(dtype, 0) + parameter.numel()
    embedding = getattr(descriptor, 'compress_type_embedding', None)
    channels = int(embedding.shape[1]) if embedding is not None and embedding.ndim == 2 else None
    hidden = getattr(fit, 'neuron', None)
    width = getattr(fit, 'dim_descrpt', None)
    return dict(model_class=type(model).__qualname__, descriptor_class=type(descriptor).__qualname__,
        frozen=not model.training and not any(p.requires_grad for p in parameters),
        has_long_range=bool(model.has_long_range), compressed=bool(descriptor.compress),
        lmax=getattr(descriptor, 'lmax', None), compressed_channels=channels,
        atom_type_count=len(model.get_type_map()),
        fitting_input_width=int(width) if width is not None else None,
        fitting_hidden_widths=list(hidden) if hidden is not None else None,
        fitting_class=type(fit).__qualname__, charge_fitting_class=type(model.charge_fitting).__qualname__,
        parameter_elements_by_dtype=storage,
        requested_outputs=['energy','force','charge'] + (['stress'] if evaluator.compute_virial else [])
                          + (['bec'] if evaluator.compute_born else []),
        physical_settings='Borrowed unchanged from evaluator; runtime key owns checkpoint/physics identity.')


@dataclass
class CompiledInferenceProgram:
    strategies: tuple
    manifest: dict
    source_root: Path

    def optimizer(self, measured_cache, *, evidence_root):
        """Register compiled schedules; unknown or unqualified costs still fall back."""
        registry = CudaLoweringRegistry()
        keys = [(s.lowering.identity, s.recipe['execution_schedule']) for s in self.strategies]
        if len(set(keys)) != len(keys):
            raise ValueError('ambiguous compiled native library/schedule')
        for strategy in self.strategies:
            registry.register(strategy.lowering, schedule=strategy.recipe['execution_schedule'])
        backends = {identity: registry.backend() for identity, _ in keys}
        return ResolvedInferenceOptimizer(measured_cache, backends,
            source_root=self.source_root, evidence_root=Path(evidence_root))


def compile_inference_pipeline(evaluator, artifacts, *, architecture, source_root,
                               environment, output, budget=PipelineCompileBudget(), config=None):
    """Compose guarded graph, local heads, PME, reverse and observable programs.

    The current fast family is frozen C32/L2 non-spin whole-system BEC inference.
    Other structures/BEC-off configurations are explicit reference decisions.
    Model guards still execute before numerical activation. No model names,
    label corrections, mesh changes or estimated performance enter selection.
    """
    artifacts = tuple(artifacts)
    if type(budget) is not PipelineCompileBudget:
        raise ValueError('explicit PipelineCompileBudget required')
    budget.validate(len(artifacts))
    root = Path(source_root).resolve()
    output = Path(output)
    manifest = dict(compiler_source_sha256=sha(root/SOURCE), architecture=architecture,
        budget=asdict(budget), ownership=pipeline_ownership_manifest(), generated=[], rejected=[],
        scope='Whole-pipeline structural compilation only. Exact-workload source-valid '
              'fidelity and three independent complete-step costs remain admission gates; '
              'capacity and long-MD qualification are separate.')
    if not evaluator.compute_born:
        manifest.update(path='reference', reason='BEC-off key uses supported reference; this fast ABI requires BEC')
        return CompiledInferenceProgram((), manifest, root)
    manifest['model_structure'] = analyze_model_structure(evaluator)
    if not manifest['model_structure']['frozen'] or not manifest['model_structure']['has_long_range']:
        manifest.update(path='reference', reason='whole-pipeline compiler requires a frozen long-range model')
        return CompiledInferenceProgram((), manifest, root)
    native, native_receipt = generate_native_strategies(evaluator, artifacts,
        architecture=architecture, source_root=root, environment=environment,
        output=output/'native', max_candidates=budget.max_native_artifacts, config=config)
    manifest['native_catalog'] = native_receipt
    generated = []
    for index, seed in enumerate(native):
        # Retained/non-streamed artifacts are not silently passed into the
        # current streamed producer/consumer ABI.
        if seed.recipe.get('execution_schedule') != 'streamed-heads-v1':
            manifest['rejected'].append(dict(name=seed.name, reason='whole-pipeline fast compiler requires streamed native ABI'))
            continue
        direct = direct_csr_strategy(seed)
        pme, pme_receipt = generate_pme_resource_strategies(direct, output=output/str(index)/'pme',
            plans=(PmeLifetimePlan('phase-regeneration','arena'),), max_candidates=1)
        graph, graph_receipt = generate_graph_resource_strategies(pme[0], output=output/str(index)/'graph',
            plans=(GraphStoragePlan('source-row'),), max_candidates=1)
        periodic, periodic_receipt = generate_periodic_geometry_strategies(graph[0],
            include_retained=False, max_candidates=1)
        if not periodic:
            manifest['rejected'].extend(periodic_receipt['rejected'])
            continue
        choices, memory_receipt = generate_graph_memory_strategies(periodic[0],
            policies=budget.memory_policies, max_candidates=len(budget.memory_policies))
        manifest['rejected'].extend(memory_receipt['rejected'])
        for strategy in choices:
            strategy.source_sha256 = dict(strategy.source_sha256, **{SOURCE:sha(root/SOURCE)})
            generated.append(strategy)
        manifest['generated'].append(dict(native=seed.name, pme=pme_receipt,
            graph=graph_receipt, periodic=periodic_receipt, memory=memory_receipt))
    assert len(generated) <= budget.max_candidates
    manifest.update(path='candidates' if generated else 'reference',
                    candidates=[dict(name=s.name, implementation=deepcopy(s.recipe),
                                     source_sha256=deepcopy(s.source_sha256)) for s in generated])
    return CompiledInferenceProgram(tuple(generated), manifest, root)
