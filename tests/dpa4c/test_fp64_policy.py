# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""precision='fp64' builds an all-FP64 DPA network from an FP32-trained checkpoint.

Converting parameters alone (``model.double()``) left DeePMD's per-module
``precision`` casts at FP32, so the first fitting GEMM failed with
``float != double``. The loader now rebuilds every module as FP64 and widens
the stored weights exactly. CPU only, through the pinned plugin's reference
driver and the dense CPU neighbor-list fixture.
"""
import itertools

import numpy as np
import pytest
import torch

from erstream.backends.dpa4c import backend
from .test_multigpu import runtime, water

PARAMS = dict(type='dp_lr', type_map=['O', 'H'],
    descriptor=dict(type='dpa4c', rcut=3.0, channels=8, lmax=2, basis_type='bessel',
                    n_radial=4, radial_modes=2, precision='float32', seed=42),
    fitting_net=dict(neuron=[8, 8], activation_function='silu', precision='float32', seed=42),
    long_range=dict(charge_net=dict(neuron=[8, 8], activation_function='silu', precision='float32', seed=7),
                    reciprocal=dict(alpha=0.4, mesh_dimensions=[8, 8, 8], spline_order=4)))
REFERENCE = dict(execution='reference', compress=False)


def checkpoint(path):
    """An FP32-trained single-head checkpoint in the plugin's training layout."""
    import deepmd_lr  # noqa: F401 - register the pinned model plugin
    from deepmd.pt_expt.model.get_model import get_model
    torch.manual_seed(1729)
    model = get_model(PARAMS)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.05 * torch.randn_like(parameter))
    assert {p.dtype for p in model.parameters()} == {torch.float32}
    state = {'model.Default.' + key: value for key, value in model.state_dict().items()}
    state['_extra_state'] = {'model_params': PARAMS, 'train_infos': {}}
    torch.save({'model': state}, path)
    return path


def evaluate(model, coord, atype, cell):
    from deepmd_lr.nvalchemi import driver
    return driver.evaluate_partitioned(model, coord, atype, cell, devices=['cpu'], compute_born=True,
        compute_virial=True, charge_spin=(0., 1.), eps_inf=1.)


def floating(value):
    if isinstance(value, torch.Tensor):
        if value.is_floating_point():
            yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from floating(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from floating(item)


def test_fp64_params_rewrite_every_module_precision():
    nested = dict(a=dict(precision='float32', b=[dict(precision='FLOAT32')]), precision='float64', use_amp=False)
    converted = backend.fp64_model_params(nested)
    assert converted == dict(a=dict(precision='float64', b=[dict(precision='float64')]), precision='float64', use_amp=False)
    assert nested['a']['precision'] == 'float32'  # the checkpoint config is not modified
    with pytest.raises(ValueError, match='use_amp'):
        backend.fp64_model_params(dict(descriptor=dict(use_amp=True)))
    with pytest.raises(ValueError, match='unknown DPA module precision'):
        backend.fp64_model_params(dict(precision='int8'))
    for alias in ('half', 'single', 'double', 'float16', 'bfloat16', 'default'):
        assert backend.fp64_model_params(dict(precision=alias)) == dict(precision='float64')


@pytest.mark.parametrize('settings, message', [
    (dict(execution='optimized', native_artifact='unused', hardware_profile='rtx5090'), 'execution=reference'),
    (dict(execution='reference'), 'compress=false'),
    (dict(execution='reference', compress=0.01), 'compress=false'),
])
def test_fp64_refuses_fp32_kernels(settings, message):
    with pytest.raises(ValueError, match=message):
        backend.validate_options(dict(precision='fp64', dpa4c=settings))
    backend.validate_options(dict(precision='fp64', dpa4c=REFERENCE))


def test_concurrent_fp64_and_mixed_loads_do_not_interfere(monkeypatch, tmp_path):
    runtime(monkeypatch)
    from concurrent.futures import ThreadPoolExecutor
    path = checkpoint(tmp_path / 'fp32.pt')
    import deepmd_lr.ase
    original = deepmd_lr.ase.get_model
    jobs = ['fp64', 'mixed'] * 4
    with ThreadPoolExecutor(4) as pool:
        models = list(pool.map(lambda p: backend.load_model(path, precision=p, device='cpu',
                                                            backend_options=REFERENCE)[0], jobs))
    for precision, model in zip(jobs, models):
        dtypes = {p.dtype for p in model.parameters()}
        assert dtypes == ({torch.float64} if precision == 'fp64' else {torch.float32}), precision
    assert deepmd_lr.ase.get_model is original


def test_fp64_network_is_all_fp64_and_agrees_with_mixed(monkeypatch, tmp_path):
    runtime(monkeypatch)
    path = checkpoint(tmp_path / 'fp32.pt')
    coord, atype, cell = water()
    # The release path (parameters converted only) is the failure mode.
    import deepmd_lr.ase
    doubled = deepmd_lr.ase.load_model(str(path), device='cpu').double()
    assert any(name.endswith('.precision=float32') for name in backend.fp64_violations(doubled))
    with pytest.raises(RuntimeError, match='dtype'):
        evaluate(doubled, coord, atype, cell)

    mixed, mixed_meta = backend.load_model(path, precision='mixed', device='cpu', backend_options=REFERENCE)
    fp64, meta = backend.load_model(path, precision='fp64', device='cpu', backend_options=REFERENCE)
    # The plugin module is never patched: a concurrent mixed load is unaffected.
    assert deepmd_lr.ase.get_model.__module__ != backend.__name__
    assert deepmd_lr.ase.load_model(str(path), device='cpu').atomic_model.fitting_net.precision == 'float32'
    assert backend.fp64_violations(fp64) == []
    tensors = list(itertools.chain(fp64.parameters(), fp64.buffers()))
    assert all(t.dtype == torch.float64 for t in tensors if t.is_floating_point())
    assert meta['precision_policy']['policy'] == 'fp64-all-network'
    assert set(meta['precision_policy']['parameter_dtypes'].values()) == {'torch.float64'}
    assert 'torch.float32' in set(meta['precision_policy']['upstream_loaded_parameter_dtypes'].values())
    assert set(mixed_meta['precision_policy']['parameter_dtypes'].values()) == {'torch.float32'}
    # FP32 weights are widened exactly, not re-trained or rounded.
    for (name, a), (other, b) in zip(mixed.named_parameters(), fp64.named_parameters(), strict=True):
        assert name == other and torch.equal(a.double(), b)

    # Every floating activation produced by any module is FP64.
    seen, wrong = [], []
    def hook(module, inputs, output):
        for tensor in floating(output):
            seen.append(module.__class__.__name__)
            if tensor.dtype != torch.float64:
                wrong.append((module.__class__.__name__, tensor.dtype))
    handles = [module.register_forward_hook(hook) for module in fp64.modules()]
    try:
        high = evaluate(fp64, coord, atype, cell)
    finally:
        for handle in handles:
            handle.remove()
    assert len(seen) > 10 and wrong == []
    for key in ('energy', 'force', 'charge', 'born_charge', 'virial', 'dE_dq'):
        assert high[key].dtype == torch.float64

    low = evaluate(mixed, coord, atype, cell)
    n = len(coord)
    errors = dict(energy=abs(float(high['energy']) - float(low['energy'])) / n,
                  **{key: float((high[key] - low[key]).abs().max())
                     for key in ('force', 'charge', 'born_charge', 'virial', 'dE_dq')})
    # FP32 network round-off only: bounds are the historical five-output gates.
    assert errors['energy'] < 1e-5 and errors['force'] < 1e-4, errors
    assert errors['charge'] < 1e-5 and errors['born_charge'] < 1e-4, errors
    assert all(np.isfinite(list(errors.values())))
    # ... and the FP64 result is not the FP32 one relabelled.
    assert errors['force'] > 0 or errors['energy'] > 0
