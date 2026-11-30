# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Model-derived contracts and scoped fitting lowering for DPA4C-LR inference.

Experimental adapter, not a qualified production engine. Existing executor
continues to own graph, charge constraints, PME and observable assembly.
"""
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from types import MethodType


@dataclass(frozen=True)
class OperatorContract:
    name: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    last_consumers: tuple[str, ...]
    execution: str


PIPELINE = (
    OperatorContract('neighbors', ('positions', 'cell', 'cutoff', 'skin'), ('edge_index', 'csr', 'edge_vectors'), ('paired_reverse',), 'global graph; retained capacity'),
    OperatorContract('descriptor', ('edge_vectors', 'edge_index', 'csr', 'coefficients'), ('descriptor', 'reverse_state'), ('charge_vjp', 'paired_reverse'), 'local; descriptor immutable until both heads finish'),
    OperatorContract('energy_fitting_vjp', ('descriptor', 'types', 'fixed_weights'), ('atom_energy', 'energy_derivative'), ('statistics_vjp', 'paired_reverse'), 'tiled local; FP32 arithmetic, FP64 energy'),
    OperatorContract('charge_fitting_vjp', ('descriptor', 'types', 'fixed_weights'), ('raw_charge', 'born_derivative'), ('charge_constraint', 'paired_reverse'), 'tiled local; preserve charge filters'),
    OperatorContract('charge_constraint', ('raw_charge', 'charge_spin'), ('charge',), ('pme', 'born_assembly'), 'global; preserve upstream semantics'),
    OperatorContract('pme', ('charge', 'positions', 'cell', 'physical_settings'), ('lr_energy', 'lr_force', 'lr_virial', 'dE_dq'), ('paired_reverse', 'observables'), 'global spread/FFT/gather; unchanged mesh'),
    OperatorContract('paired_reverse', ('energy_derivative', 'born_derivative', 'dE_dq', 'reverse_state', 'edge_index', 'csr'), ('local_force', 'born_response', 'virial_tiles'), ('observables',), 'layout-dependent reduction; FP64 final accumulation'),
    OperatorContract('observables', ('atom_energy', 'lr_energy', 'local_force', 'lr_force', 'born_response', 'charge', 'virial_tiles', 'lr_virial', 'eps_inf'), ('energy', 'force', 'stress', 'bec'), ('caller',), 'no output alias of mutable workspaces'),
)


def analyze_fitting(fit, tile=32768):
    """Inspect structure; never infer a path from species names."""
    import torch
    from deepmd.kernels.cuda.graph_fitting import fitting_eligible, fitting_operator_arguments
    if tile < 1:
        raise ValueError('tile must be positive')
    if fit.training or not fitting_eligible(fit):
        return dict(eligible=False, path='reference', reason='unsupported or non-frozen fitting structure')
    net = fitting_operator_arguments(fit)
    device = net.weights[0].device
    capability = torch.cuda.get_device_capability(device) if device.type == 'cuda' else None
    eligible = capability is not None and capability[0] >= 8
    return dict(eligible=eligible, path='readonly_tensor_fitting' if eligible else 'reference',
                input_width=int(net.weights[0].shape[0]), hidden_widths=[int(w.shape[1]) for w in net.weights],
                activation=int(net.activation), residuals=list(map(bool, net.residuals)),
                device=str(device), capability=capability, tile=int(tile),
                arithmetic='tf32x3 with FP32 storage, FP64 energy',
                derivative_storage='N * input_width * 4 bytes; retained for paired reverse',
                removed='full descriptor-to-FP32 copy and N-element all-ones fitting seed',
                tuning_status='explicit candidate tile; not autotuned or promoted',
                reason=None if eligible else 'requires CUDA compute capability >= 8')


@contextmanager
def fitting_lowering(tile=32768):
    """Scope an experimental implementation; unsupported fits use prior path."""
    import torch
    from erstream.backends.dpa4c.runtime_ops import sto_inference_executor as executor
    from deepmd.kernels.cuda.graph_fitting import fitting_operator_arguments
    from erstream.backends.dpa4c.runtime_ops.dpa4clr_tensor_fitting import energy_gradient
    original = executor.owned_fitting
    records = dict(calls=0, fallbacks=0, repacks=0, models=[], pipeline=[asdict(c) for c in PIPELINE])
    cache = {}

    @contextmanager
    def owned(atomic_model, invocation):
        fit = atomic_model.fitting_net
        plan = analyze_fitting(fit, tile)
        if not plan['eligible']:
            records['fallbacks'] += 1
            with original(atomic_model, invocation):
                yield
            return
        sentinel = object()
        previous = fit.__dict__.get('call_graph', sentinel)

        def call_graph(self, descriptor, atype, gr=None, g2=None, h2=None, fparam=None, aparam=None):
            if fparam is not None or aparam is not None or descriptor.device.type != 'cuda':
                raise ValueError('unsupported fitting inputs')
            if invocation.energy_leaf is not None:
                raise RuntimeError('multiple energy fitting calls in one invocation')
            signature = (id(self), tuple((p.data_ptr(), p._version) for p in self.parameters()))
            if signature not in cache:
                net = fitting_operator_arguments(self)
                cache.clear()
                packed = [w.T.contiguous() for w in net.weights]
                ready = torch.cuda.Event()
                ready.record(torch.cuda.current_stream(descriptor.device))
                cache[signature] = (packed, ready)
                records['repacks'] += 1
                records['models'].append(plan)
            packed, ready = cache[signature]
            torch.cuda.current_stream(descriptor.device).wait_event(ready)
            with torch.no_grad():
                energy, derivative = energy_gradient(self, descriptor, atype.contiguous(),
                    torch.ones(1, dtype=torch.float64, device=descriptor.device),
                    self.bias_atom_e.to(torch.float64).reshape(-1).contiguous(),
                    packed=packed, tile=tile)
            invocation.energy_derivative = derivative
            invocation.energy_leaf = energy.detach().requires_grad_(True)
            records['calls'] += 1
            return {self.var_name: invocation.energy_leaf}

        fit.call_graph = MethodType(call_graph, fit)
        try:
            yield
        finally:
            if previous is sentinel:
                del fit.call_graph
            else:
                fit.call_graph = previous

    executor.owned_fitting = owned
    try:
        yield records
    finally:
        executor.owned_fitting = original
        cache.clear()
