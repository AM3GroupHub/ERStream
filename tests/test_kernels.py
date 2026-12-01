# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""CPU model gates and opt-in real cuEquivariance GPU qualification."""
import copy
import json

import numpy as np
import pytest
import torch
from ase import Atoms

from erstream import build_evaluator
from erstream.models import load_model
from erstream.models.kernels import apply_kernels, model_signature
from erstream.models.precision import assert_mixed, protected_kernel_modules
from test_model_pipeline import model_path, small_model  # noqa: F401


def frozen_model():
    return small_model().requires_grad_(False)


def options(model, kind, backend='torch_reference'):
    signature = model_signature(model)
    return {k: dict(signature=signature, **({'backend': backend} if k == 'indexed' else {}))
            for k in (['radial', 'indexed'] if kind == 'both' else [kind])}


def error(a, b):
    a, b = torch.as_tensor(np.asarray(a)), torch.as_tensor(np.asarray(b))
    absolute = float((a-b).abs().max())
    return {'abs': absolute, 'rel': absolute / max(float(b.abs().max()), 1e-300)}


def test_signature_and_refusals():
    m = frozen_model()
    sig = model_signature(m)
    changed = copy.deepcopy(m)
    with torch.no_grad():
        next(changed.interactions[0].conv_tp_weights.parameters()).add_(.01)
    assert model_signature(changed) != sig
    with pytest.raises(ValueError, match='signature mismatch'):
        apply_kernels(changed, {'radial': {'signature': sig}})
    with pytest.raises(ValueError, match='intervals'):
        apply_kernels(m, {'radial': dict(signature=sig, intervals=2)})
    m.radial_embedding.apply_cutoff = False
    with pytest.raises(ValueError, match='embedded polynomial cutoff'):
        apply_kernels(m, options(m, 'radial'))


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_index_bookkeeping(dtype):
    from erstream.models.indexed_cueq import TorchIndexedReference
    class Product(torch.nn.Module):
        def forward(self, x, angular, weights):
            return x * angular * weights
    x = torch.randn(7, 3, dtype=dtype, requires_grad=True)
    a = torch.randn(6, 3, dtype=dtype, requires_grad=True)
    w = torch.randn(6, 3, dtype=dtype, requires_grad=True)
    s = torch.tensor([4, 0, 4, 2, 1, 0])
    d = torch.tensor([2, 0, 2, 0, 2, 2])  # repeats, gaps, no sorting, unused node rows
    actual = TorchIndexedReference(Product())(x, a, w, indices_1=s, indices_out=d, size_out=5)
    expected = torch.zeros(5, 3, dtype=dtype)
    for edge in range(6):
        expected[d[edge]] = expected[d[edge]] + x[s[edge]] * a[edge] * w[edge]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for result in (actual, expected):
        grads = torch.autograd.grad(result.square().sum(), (x, a, w), create_graph=True)
        if result is actual:
            ref_grads = grads
        else:
            for g, ref in zip(grads, ref_grads):
                torch.testing.assert_close(g, ref, atol=0, rtol=0)
    empty = TorchIndexedReference(Product())(x, a[:0], w[:0], indices_1=s[:0], indices_out=d[:0], size_out=5)
    assert empty.shape == (5, 3) and torch.count_nonzero(empty) == 0


def test_radial_derivatives_and_domain():
    m = frozen_model()
    exact = copy.deepcopy(m)
    apply_kernels(m, options(m, 'radial'))
    # Knot, neighboring points, cutoff, beyond cutoff and disconnected padded edges.
    r = torch.tensor([[.125], [.125 + 3.875/8192], [.71], [1.3], [3.999], [4.], [8.]], requires_grad=True)
    basis, _ = exact.radial_embedding(r, None, None, None)
    a = exact.interactions[0].conv_tp_weights(basis)
    b = m.interactions[0].conv_tp_weights(r)
    for order in range(3):
        torch.testing.assert_close(a, b, atol=[1e-12, 1e-10, 1e-6][order], rtol=1e-6)
        if order < 2:
            a, = torch.autograd.grad(a.sum(), r, create_graph=True)
            b, = torch.autograd.grad(b.sum(), r, create_graph=True)
    with pytest.raises(ValueError, match='below table'):
        m.radial_embedding(torch.tensor([[.01]]), None, None, None)
    with torch.no_grad():
        m.interactions[0].conv_tp_weights.coefficients.add_(1)
    with pytest.raises(ValueError, match='immutable'):
        m.interactions[0].conv_tp_weights(r)


@pytest.mark.parametrize('precision', ['fp64', 'mixed'])
@pytest.mark.parametrize('periodic', [False, True])
@pytest.mark.parametrize('kind', ['indexed', 'radial', 'both'])
def test_pipeline_gate(model_path, periodic, kind, precision, tmp_path):
    engine, _ = load_model(model_path, precision=precision, cueq=False, device='cpu', kernels={})
    kernel_set = options(engine.model, kind)
    atoms = Atoms('HOHH', positions=[[.2, .3, .4], [23.5, .4, .3], [1.2, .7, .6], [2.8, 1.1, .8]],
                  cell=[24]*3, pbc=periodic)
    outputs = []
    for config in ({}, kernel_set):
        ev = build_evaluator(model_path, atoms, devices=['cpu'], cueq=False, precision=precision, tiles=2,
                             compute_born=True, compute_virial=periodic, warmup=False,
                             mesh_spacing=1.5, solver_kwargs={'near_backend': 'cpu'}, kernels=config)
        try:
            if precision == 'mixed':
                counts = assert_mixed(ev.model.model)
                assert set(counts['backbone']) == {'torch.float32'}
            energy, force = ev(torch.tensor(atoms.positions))
            out = dict(energy=energy, force=force.numpy(), pair=ev.ev.results['born'].numpy())
            if periodic:
                out.update(virial=ev.virial.copy(), stress=ev.stress.copy())
            else:
                # Public open-boundary stress is deliberately undefined. Test
                # the tile virial using exactly the same open graph and dq.
                ts = ev.ev.tileset()
                ts.pass1(torch.tensor(atoms.positions), True, False)
                ts.pass2(ev.results['dE_dq'], compute_virial=True)
                out['virial'] = ts.virial.numpy().copy()
            outputs.append(out)
        finally:
            ev.close()
    report = {k: error(outputs[1][k], outputs[0][k]) for k in outputs[0]}
    report['pair_components'] = [[error(outputs[1]['pair'][:, i, j], outputs[0]['pair'][:, i, j])
                                  for j in range(3)] for i in range(3)]
    print(f'KERNEL_GATE {kind} periodic={periodic} {json.dumps(report, sort_keys=True)}')
    (tmp_path / 'kernel-gate.json').write_text(json.dumps(report, indent=2))
    if precision == 'mixed':
        # Same-policy general path: documented approximation gate, including
        # every pair component, virial and periodic stress.
        for name in outputs[0]:
            torch.testing.assert_close(torch.as_tensor(outputs[1][name]), torch.as_tensor(outputs[0][name]),
                                       atol=1e-6, rtol=1e-6, msg=name)
        return
    # Exact lowering's FP64 contract; approximation is additionally measured
    # against this strict CPU fixture gate, while its advertised gate is 1e-6.
    for quantity in report.values():
        if isinstance(quantity, dict):
            assert quantity['rel'] <= 1e-10
    for row in report['pair_components']:
        assert all(v['rel'] <= 1e-10 for v in row)


@pytest.mark.parametrize('kind', ['radial', 'indexed', 'both'])
def test_mixed_transform_contract(model_path, kind):
    engine, _ = load_model(model_path, precision='mixed', cueq=False, device='cpu', kernels={})
    engine, meta = load_model(model_path, precision='mixed', cueq=False, device='cpu',
                              kernels=options(engine.model, kind))
    model = engine.model
    counts = assert_mixed(model)
    assert counts == meta['precision_policy']['resolved_dtype_counts']
    assert set(counts['backbone']) == {'torch.float32'}
    tables = protected_kernel_modules(model)
    assert bool(tables) == (kind != 'indexed')
    for name, table in tables.items():
        assert table.coefficients.dtype == torch.float64
        r = torch.tensor([[.71], [1.3]], dtype=torch.float32, requires_grad=True)
        y = table(r)
        assert y.dtype == torch.float32
        d1, = torch.autograd.grad(y.sum(), r, create_graph=True)
        d2, = torch.autograd.grad(d1.sum(), r)
        assert d1.dtype == d2.dtype == torch.float32
        assert meta['precision_policy']['protected_kernel_modules'][name]['output_dtype'] == 'torch.float32'
    # Neither the indexed wrapper nor unrelated constants receive protection.
    model.interactions[0].register_buffer('unexpected', torch.ones(2, dtype=torch.float64))
    with pytest.raises(ValueError, match='backbone requires torch.float32'):
        assert_mixed(model)
    del model.interactions[0].unexpected
    if tables:
        table = next(iter(tables.values()))
        table.dtype = torch.float64
        with pytest.raises(ValueError, match='requires torch.float32 output'):
            assert_mixed(model)
        table.dtype = torch.float32
        table.float()
        with pytest.raises(ValueError, match='protected requires torch.float64'):
            assert_mixed(model)


@pytest.mark.gpu
def test_b200_t1_mixed_radial_indexed_setup(tmp_path):
    """B200 mixed T1 radial/indexed setup options on a small fixture; no capacity claim."""
    if not torch.cuda.is_available():
        pytest.skip('CUDA required; intended for B200')
    path = tmp_path / 't1.model'
    torch.save(small_model(num_interactions=1), path)
    engine, _ = load_model(path, precision='mixed', cueq=True, device='cuda:0', kernels={})
    kernel_set = options(engine.model, 'both', 'cueq')
    kernel_set['radial'].update(intervals=8192, lo=.125)
    # Populate all 4x4x4 tiles without the original 1,536,000-atom allocation.
    atoms = Atoms('HOH', positions=[[1., 1., 1.], [1.9, 1.2, 1.], [.8, 1.9, 1.1]],
                  cell=[8.]*3, pbc=True).repeat((4, 4, 4))
    ev = build_evaluator(path, atoms, devices=['cuda:0'], precision='mixed', cueq=True,
                         tiles=(4, 4, 4), pair_schedule='one_hop', kernels=kernel_set,
                         compute_born=True, warmup=False, mesh_spacing=1.5)
    try:
        counts = assert_mixed(ev.model.model)
        assert set(counts['backbone']) == {'torch.float32'}
        assert counts == ev.plan['precision_policy']['resolved_dtype_counts']
        assert ev.plan['pair_schedule'] == 'one_hop'
        # The cueq indexed transform reuses TP state; it must add no FP64 state.
        for block in ev.model.model.interactions:
            assert all(t.dtype == torch.float32 for t in (*block.conv_tp.parameters(), *block.conv_tp.buffers())
                       if t.is_floating_point())
    finally:
        ev.close()


@pytest.mark.gpu
@pytest.mark.parametrize('periodic', [False, True])
@pytest.mark.parametrize('kind', ['indexed', 'radial', 'both'])
@pytest.mark.parametrize('precision', ['fp64', 'mixed'])
def test_real_cueq_gate(model_path, periodic, kind, precision):
    if not torch.cuda.is_available():
        pytest.skip('CUDA required; caller runs on B200')
    engine, _ = load_model(model_path, precision=precision, cueq=True, device='cuda:0', kernels={})
    kernel_set = options(engine.model, kind, 'cueq')
    atoms = Atoms('HOHH', positions=[[.2, .3, .4], [23.5, .4, .3], [1.2, .7, .6], [2.8, 1.1, .8]],
                  cell=[24]*3, pbc=periodic)
    outputs = []
    runs = [(precision, {}), (precision, kernel_set)] + ([('fp64', {})] if precision == 'mixed' else [])
    for run_precision, config in runs:
        ev = build_evaluator(model_path, atoms, devices=['cuda:0'], precision=run_precision, tiles=2, cueq=True,
                             compute_born=True, compute_virial=periodic, warmup=False, mesh_spacing=1.5,
                             kernels=config)
        try:
            e, f = ev(torch.tensor(atoms.positions, device='cuda:0'))
            out = [torch.tensor(e), f.cpu(), ev.ev.results['born'].cpu()]
            if not periodic:
                ts = ev.ev.tileset()
                ts.pass1(torch.tensor(atoms.positions, device='cuda:0'), True, False)
                ts.pass2(ev.results['dE_dq'], compute_virial=True)
                out += [ts.virial.cpu().clone()]
            if periodic:
                out += [torch.tensor(ev.virial), torch.tensor(ev.stress)]
            outputs.append(out)
        finally:
            ev.close()
    if precision == 'mixed':
        # Two mixed runs differ by FP32 rounding of either one, so each is compared with FP64.
        for output in outputs[:2]:
            for actual, ref in zip(output, outputs[2]):
                torch.testing.assert_close(actual.double(), ref.double(), atol=1e-5, rtol=1e-5)
        return
    tolerance = 1e-10 if kind == 'indexed' and precision == 'fp64' else 1e-6
    for actual, ref in zip(outputs[1], outputs[0]):
        torch.testing.assert_close(actual, ref, atol=tolerance, rtol=tolerance)
        if kind == 'indexed' and precision == 'fp64':
            assert error(actual, ref)['rel'] <= 1e-10
    if kind == 'indexed' and precision == 'fp64':
        for i in range(3):
            for j in range(3):
                assert error(outputs[1][2][:, i, j], outputs[0][2][:, i, j])['rel'] <= 1e-10


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_transformed_block_rounding(dtype):
    m = frozen_model().to(dtype)
    original = copy.deepcopy(m.interactions[1])
    apply_kernels(m, options(m, 'indexed'))
    block = m.interactions[1]
    n, e = 7, 11
    attrs = torch.eye(2, dtype=dtype)[torch.arange(n) % 2]
    x = torch.randn(n, original.node_feats_irreps.dim, dtype=dtype, requires_grad=True)
    angular = torch.randn(e, original.edge_attrs_irreps.dim, dtype=dtype, requires_grad=True)
    radial = torch.randn(e, original.edge_feats_irreps.dim, dtype=dtype, requires_grad=True)
    edges = torch.tensor([[0, 4, 0, 2, 3, 3, 4, 5, 0, 1, 1], [2, 0, 2, 0, 2, 0, 2, 2, 0, 2, 0]])
    outputs = [b(attrs, x, angular, radial, edges) for b in (original, block)]
    for a, b in zip(*outputs):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    gradients = [torch.autograd.grad(sum(v.square().sum() for v in out), (x, angular, radial)) for out in outputs]
    for a, b in zip(*gradients):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    with pytest.raises(ValueError, match='LAMMPS'):
        block(attrs, x, angular, radial, edges, lammps_class=object())
    block.train()
    with pytest.raises(ValueError, match='eval mode'):
        block(attrs, x, angular, radial, edges)


def test_fast_path_explicit_tiles_refusal():
    with pytest.raises(ValueError, match='explicit tiles'):
        build_evaluator('unused', Atoms('H'), kernels={'indexed': {'signature': 'unused'}})


def test_indexed_state_and_native_backend_refusal():
    m = frozen_model()
    with pytest.raises(ValueError, match='ChannelWiseTensorProduct|cuEquivariance 0.12.0 dependency'):
        apply_kernels(m, options(m, 'indexed', 'cueq'))
    apply_kernels(m, options(m, 'indexed'))
    block = m.interactions[0]
    with torch.no_grad():
        next(block.parameters()).add_(1)
    with pytest.raises(ValueError, match='frozen interaction state changed'):
        block(torch.eye(2), torch.zeros(2, block.node_feats_irreps.dim),
              torch.zeros(1, block.edge_attrs_irreps.dim),
              torch.zeros(1, block.edge_feats_irreps.dim), torch.tensor([[0], [1]]))


def test_signature_does_not_depend_on_device(monkeypatch):
    """Each GPU process must resolve the same signature; PyTorch describes parameter containers with their device."""
    model = torch.nn.Module()
    model.weights = torch.nn.ParameterList([torch.nn.Parameter(torch.arange(4.))])
    model.named = torch.nn.ParameterDict({'a': torch.nn.Parameter(torch.ones(2))})
    signatures = []
    for device in ('cuda:0', 'cuda:1'):
        for container in (torch.nn.ParameterList, torch.nn.ParameterDict):
            monkeypatch.setattr(container, 'extra_repr', lambda self, device=device: f'Parameter ({device})')
        signatures.append(model_signature(model))
    assert signatures[0] == signatures[1]
    with torch.no_grad():
        model.weights[0][1] += 1e-6
    assert model_signature(model) != signatures[0]
    # Entry order and descriptions written by subclasses still count.
    values = dict(a=torch.nn.Parameter(torch.ones(2)), b=torch.nn.Parameter(torch.ones(2)))
    ordered = []
    for names in (('a', 'b'), ('b', 'a')):
        model = torch.nn.Module()
        model.named = torch.nn.ParameterDict()
        for name in names:
            model.named[name] = values[name]
        ordered.append(model_signature(model))
    assert ordered[0] != ordered[1]

    class Custom(torch.nn.ParameterList):
        text = 'first'

        def extra_repr(self):
            return type(self).text

    model = torch.nn.Module()
    model.weights = Custom([values['a']])
    first = model_signature(model)
    Custom.text = 'second'
    assert model_signature(model) != first
