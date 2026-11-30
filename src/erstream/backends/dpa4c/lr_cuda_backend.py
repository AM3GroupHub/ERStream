# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Concrete lowering over qualified CUDA/Triton kernels and native PME FFTs.

The caller supplies an already compressed, frozen evaluator and runtime keys.
This adapter changes scheduling/ownership only, and is currently scoped to the
qualified C32/L2 non-spin, single-GPU BEC inference ABI. Unknown models fall back.
"""
from contextlib import ExitStack, contextmanager
import hashlib
import importlib
import os
from pathlib import Path

from .config import resolve_config, validate_neighbor_recipe
from .compat.toolkit_ops import eligibility_reason
from .build import read_native_record
from .lr_inference_executor import InferenceBackend, UnsupportedPlan
from .lr_observable_cache import observable_cache_retirement


def invalidate_derived_graph(evaluator):
    """Request producer reconstruction without rebinding integrator forces."""
    evaluator._partitions = None
    evaluator._reference_positions = None


class CudaInferenceLowering:
    def __init__(self, evaluator, *, source_root: Path, candidate: Path,
                 environment: dict[str,str], output: Path, config=None):
        self.config = resolve_config(config)
        self.evaluator = evaluator
        self.source_root = source_root.resolve()
        self.candidate = candidate.resolve()
        self.environment = dict(environment)
        self.output = output.resolve()
        self.build = read_native_record(self.candidate)
        self.library = Path(self.build['library'])
        self.identity = self.build['library_sha256']
        self._parameters = self._parameter_identity()
        self.activations = []

    def _parameter_identity(self):
        return tuple((id(p), p.data_ptr(), p._version, p.requires_grad)
                     for p in self.evaluator.model.parameters())

    def eligible(self, workload, recipe):
        import torch
        ev = self.evaluator
        if (torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32
                or torch.get_float32_matmul_precision() != 'highest'):
            return 'requires qualified highest FP32 charge arithmetic'
        if recipe.get('native_library_sha256') != self.identity:
            return 'native library identity mismatch'
        if self.build.get('status') != 'built' or not self.build.get('energy_seed'):
            return 'unsupported native ABI'
        if len(ev.devices) != 1 or not ev._whole_system or not ev.compute_born:
            return 'requires one whole-system GPU and BEC'
        if workload.nodes != ev.n_atoms or workload.graph_layout != 'canonical-int32':
            return 'node count or graph layout mismatch'
        capability = '.'.join(map(str, torch.cuda.get_device_capability(ev.home)))
        if capability != self.build['architecture'] or workload.architecture != capability:
            return 'unsupported GPU architecture'
        if not recipe.get('single_stream') or recipe.get('final_accumulation') != 'float64':
            return 'unsupported scheduling or accumulation contract'
        if bool(recipe.get('folded_pair_tables')) != bool(self.build.get('folded_pair_tables')):
            return 'pair-table ABI mismatch'
        if bool(recipe.get('recompute_state')) != bool(self.build.get('recompute_state')):
            return 'moment-state producer/consumer ABI mismatch'
        semantic_abi = recipe.get('semantic_abi_sha256')
        if semantic_abi is not None:
            from .lr_strategy_family import dpa4c_bec_family_sha256
            try:
                expected = dpa4c_bec_family_sha256(self.build)
            except ValueError as exc:
                return str(exc)
            if semantic_abi != expected or workload.kernel_abi_sha256 != expected:
                return 'public semantic ABI mismatch'
        elif workload.kernel_abi_sha256 != self.identity:
            return 'unregistered public semantic ABI'
        if not recipe.get('identity_order_elision') or recipe.get('fitting') != 'readonly':
            return 'unsupported lowering recipe'
        model = ev.model
        descriptor = model.atomic_model.descriptor
        if model.training or not model.has_long_range or not descriptor.compress:
            return 'requires frozen compressed long-range model'
        if any(p.requires_grad for p in model.parameters()) or self._parameter_identity() != self._parameters:
            return 'model parameters are not frozen or have changed'
        if descriptor.lmax != 2 or descriptor.compress_type_embedding.shape[1] != 32:
            return 'unsupported descriptor structure'
        if descriptor.compress_spin_pair.numel() or descriptor.compress_spin_type.numel():
            return 'spin-conditioned models are unsupported'
        from deepmd.kernels.cuda.graph_fitting import fitting_eligible
        if not fitting_eligible(model.atomic_model.fitting_net):
            return 'unsupported energy fitting structure'
        try:
            validate_neighbor_recipe(self.config, recipe)
        except ValueError as exc:
            return str(exc)
        return eligibility_reason(self.config.toolkit_ops, recipe.get('toolkit_source_identity'))

    def backend(self):
        return InferenceBackend(self.eligible, self.activate)

    @contextmanager
    def activate(self, recipe):
        config = resolve_config(getattr(self, 'config', None))
        try:
            validate_neighbor_recipe(config, recipe)
        except ValueError as exc:
            raise UnsupportedPlan(str(exc)) from exc
        if hashlib.sha256(self.library.read_bytes()).hexdigest() != self.identity:
            raise UnsupportedPlan('native library source has changed')
        settings = dict(self.environment, DPA4CLR_RETIRE_REVERSE='1' if recipe.get('retire_reverse') else '0')
        required = dict(STO_EXECUTOR_EARLY_HEADS='1', STO_EXECUTOR_TILED_CHARGE='1',
            STO_EXECUTOR_TWO_STREAM='0', STO_EXECUTOR_CHARGE_GRAPH='0',
            STO_EXECUTOR_REUSE_DESCRIPTOR='1', STO_PLAN_DROP_SHIFTS='1', STO_PLAN_INDEX32='1')
        if any(settings.get(k) != v for k,v in required.items()):
            raise UnsupportedPlan('unsupported execution environment')
        previous = {name:os.environ.get(name) for name in settings}
        # Runtime helpers belong to this package.
        self.output.mkdir(parents=True, exist_ok=True)
        run = self.output/f'activation-{len(self.activations)}'
        run.mkdir(exist_ok=False)
        record = dict(recipe=dict(recipe), status='entering')
        self.activations.append(record)
        try:
            os.environ.update(settings)
            # Resolve helpers without editing interpreter search paths.
            names = ('dpa4clr_graph_layout','dpa4clr_inference_optimizer','sto_minimal_graph',
                     'sto_pme_plan','sto_inference_executor','sto_destination_graph','sto_tensor_fitting_v2')
            if self.build.get('recompute_state'):
                names += ('dpa4clr_state_recompute',)
            modules = {name:importlib.import_module(__package__ + '.runtime_ops.' + name) for name in names}
            for name,module in modules.items():
                if Path(module.__file__).resolve() != Path(__file__).with_name('runtime_ops')/f'{name}.py':
                    raise UnsupportedPlan('unexpected lowering module: '+name)
            invalidate_derived_graph(self.evaluator)
            with ExitStack() as stack:
                # Registered first so it runs after all dispatch hooks restore.
                stack.callback(invalidate_derived_graph, self.evaluator)
                if recipe.get('retire_observable_cache'):
                    stack.enter_context(observable_cache_retirement(type(self.evaluator)))
                stack.enter_context(modules['dpa4clr_graph_layout'].canonical_identity_elision())
                fitting = stack.enter_context(modules['dpa4clr_inference_optimizer'].fitting_lowering(recipe.get('fitting_subtile', recipe['node_tile'])))
                stack.enter_context(modules['sto_minimal_graph'].discard_edge_shift_copy(index32=True, config=config))
                pme = stack.enter_context(modules['sto_pme_plan'].pme_plan(run/'pme',
                    prime=settings.get('STO_PLAN_PRIME')=='1', lifetimes=settings.get('STO_PLAN_LIFETIMES')=='1',
                    spectral=settings.get('STO_PLAN_SPECTRAL')=='1', prime_heads=settings.get('STO_PLAN_PRIME_HEADS')=='1',
                    toolkit_ops=config.toolkit_ops))
                if self.build.get('recompute_state'):
                    record['state_lowering'] = stack.enter_context(
                        modules['dpa4clr_state_recompute'].state_recomputed_forward())
                executor = stack.enter_context(modules['sto_inference_executor'].inference_executor(self.candidate))
                record['neighbor_source'] = stack.enter_context(modules['sto_destination_graph'].destination_graph(run/'graph', config=config))
                stack.enter_context(modules['sto_tensor_fitting_v2'].tensor_fitting())
                record['status']='active'
                try:
                    yield record
                finally:
                    record.update(executor_calls=dict(executor.calls),fitting_calls=fitting['calls'],pme_calls=pme['planned_calls'])
            record['status']='restored'
        except BaseException as exc:
            record.update(status='failed',error=repr(exc))
            raise
        finally:
            # Package resolution leaves interpreter search paths unchanged.
            for name,value in previous.items():
                if value is None:os.environ.pop(name,None)
                else:os.environ[name]=value
