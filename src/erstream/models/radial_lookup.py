# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Checkpoint-built quintic Hermite radial+MLP lookup, differentiable in radius.

Coefficient construction is build_coefficients' value/D1/D2 formula. CUDA mixed
evaluation is fused DD32 for values, first and second radial derivatives (the
multi-hop Z*(pair) strain lanes); third and higher orders use the FP64 Torch
reference of the same table. CPU/FP64 use Torch Horner.
No native-MLP fallback or extrapolation.
"""
import copy
import math

import torch


DEFAULT_INTERVALS, DEFAULT_LO = 8192, .125


def validate_radial(model, config):
    from mace.modules.blocks import RadialEmbeddingBlock
    from mace.modules.radial import BesselBasis, PolynomialCutoff
    from e3nn.nn import FullyConnectedNet
    radial = model.radial_embedding
    if set(config) - {'signature', 'intervals', 'lo'}:
        raise ValueError('radial: unknown option')
    intervals, lo = config.get('intervals', DEFAULT_INTERVALS), config.get('lo', DEFAULT_LO)
    if type(intervals) is not int or not 16 <= intervals <= 65536:
        raise ValueError('radial: intervals must be integer in [16, 65536]')
    if type(lo) not in (int, float) or not math.isfinite(lo) or not 0 < lo < float(radial.cutoff_fn.r_max):
        raise ValueError('radial: require 0 < lo < cutoff')
    if (type(radial) is not RadialEmbeddingBlock or type(radial.bessel_fn) is not BesselBasis
            or type(radial.cutoff_fn) is not PolynomialCutoff
            or hasattr(radial, 'distance_transform') or not radial.apply_cutoff):
        raise ValueError('radial: pure Bessel with embedded polynomial cutoff required')
    if any(type(b.conv_tp_weights) is not FullyConnectedNet for b in model.interactions):
        raise ValueError('radial: e3nn FullyConnectedNet required')
    if any(layer.act is not None and getattr(layer.act, 'f', None) is not torch.nn.functional.silu
           for b in model.interactions for layer in b.conv_tp_weights):
        raise ValueError('radial: smooth normalized SiLU MLP required')
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError('radial: frozen model parameters required')
    # Only the loader's declared dtype boundary may be removed on offline copies.
    from .precision import _float_boundary
    for m in [radial, *(b.conv_tp_weights for b in model.interactions)]:
        if any(h is not _float_boundary for h in m._forward_pre_hooks.values()) or m._forward_hooks:
            raise ValueError('radial: unknown hooks on radial/MLP')
        if any(c._forward_pre_hooks or c._forward_hooks for c in list(m.modules())[1:]):
            raise ValueError('radial: descendant hooks unsupported')


def build_coefficients(radial, mlp, lo, hi, intervals):
    radial, mlp = _exact_copies(radial, mlp)
    h = (hi - lo) / intervals
    grid = lo + torch.arange(intervals + 1, dtype=torch.float64) * h
    values, first, second = [], [], []
    with torch.enable_grad():
        for begin in range(0, len(grid), 256):
            r = grid[begin:begin + 256, None].clone().requires_grad_(True)
            basis, cutoff = radial(r, None, None, None)
            if cutoff is not None:
                raise ValueError('radial: unexpected separate cutoff')
            y = mlp(basis)
            d1, d2 = [], []
            for col in range(y.shape[1]):
                g, = torch.autograd.grad(y[:, col].sum(), r, create_graph=True, retain_graph=True)
                gg, = torch.autograd.grad(g.sum(), r, retain_graph=True)
                d1.append(g[:, 0].detach())
                d2.append(gg[:, 0].detach())
            values.append(y.detach())
            first.append(torch.stack(d1, 1))
            second.append(torch.stack(d2, 1))
    y, g, gg = torch.cat(values), torch.cat(first), torch.cat(second)
    c0, c1, c2 = y[:-1], h * g[:-1], .5 * h * h * gg[:-1]
    a = y[1:] - (c0 + c1 + c2)
    b = h * g[1:] - (c1 + 2 * c2)
    d = h * h * gg[1:] - 2 * c2
    c = torch.stack((c0, c1, c2, 10*a - 4*b + .5*d, -15*a + 7*b - d, 6*a - 3*b + .5*d), 1)
    if not torch.isfinite(c).all():
        raise ValueError('radial: nonfinite coefficients')
    # Outside the cutoff, embedded Bessel*cutoff is zero; require MLP(0)=0.
    if torch.count_nonzero(mlp(torch.zeros(1, basis.shape[1], dtype=torch.float64))):
        raise ValueError('radial: zero-preserving MLP required for compact support')
    return c.contiguous()


class RadiusEmbedding(torch.nn.Module):
    """Radius routing adapted from bind_radial; strict domain replaces fallback.
    """
    def __init__(self, exact, lo):
        super().__init__()
        self.exact, self.lo = exact, lo
        self.cutoff_fn = exact.cutoff_fn
        self.input_dtype = next(exact.buffers()).dtype

    def forward(self, lengths, node_attrs, edge_index, atomic_numbers):
        if lengths.ndim != 2 or lengths.shape[1] != 1:
            raise ValueError('radial: finite (E,1) radii required')
        from .indexed_cueq import _prepared
        if lengths.is_cuda or _prepared.get():
            torch._assert_async(torch.isfinite(lengths).all(), 'radial: finite radii required')
            torch._assert_async((lengths >= self.lo).all(), 'radial: radius below table domain')
        elif not bool(torch.isfinite(lengths).all()):
            raise ValueError('radial: finite (E,1) radii required')
        if not (lengths.is_cuda or _prepared.get()) and bool((lengths < self.lo).any()):
            raise ValueError(f'radial: radius below table lo={self.lo}; extrapolation refused')
        if self.training:
            raise ValueError('radial: eval mode required')
        return lengths.to(self.input_dtype), None


class HermiteWeights(torch.nn.Module):
    """Protected FP64 table, fused CUDA DD32 or reference Torch interpolation.

    Installed after mixed normalization; precision.dtype_counts recognizes only
    this concrete module type. Casting or moving immutable tables needs reload.
    """
    def __init__(self, coefficients, lo, hi, dtype):
        super().__init__()
        if coefficients.dtype != torch.float64 or dtype not in (torch.float32, torch.float64):
            raise ValueError('radial: FP64 coefficients and FP32/FP64 output required')
        if (coefficients.ndim != 3 or coefficients.shape[1] != 6 or not coefficients.is_contiguous()
                or not coefficients.shape[0] or not coefficients.shape[2] or coefficients.requires_grad):
            raise ValueError('radial: frozen contiguous (K,6,W) coefficients required')
        self.register_buffer('coefficients', coefficients)
        self.lo, self.hi, self.dtype = lo, hi, dtype
        self.h = (hi - lo) / len(coefficients)
        self._stamp = (coefficients._version, coefficients.data_ptr(), coefficients.dtype)
        # Derived FP32 (high, low) split for the fused CUDA kernel; a cache, not model state.
        self._split = None

    def forward(self, radius):
        c = self.coefficients
        if (c._version, c.data_ptr(), c.dtype) != self._stamp:
            raise ValueError('radial: immutable FP64 table changed; reload checkpoint')
        if radius.ndim != 2 or radius.shape[1] != 1:
            raise ValueError('radial: finite (E,1) radii required')
        if radius.device != c.device or radius.dtype not in (torch.float32, torch.float64):
            raise ValueError('radial: FP32/FP64 radii on the table device required')
        if radius.is_cuda and self.dtype == torch.float32:
            # The fused forward checks finite/domain on device, without Torch
            # validation launches or host synchronization on the hot path.
            if self._split is None or self._split[0].device != c.device:
                from .radial_triton import split
                self._split = split(c)
            return _MixedRadial.apply(radius, c, *self._split, self.lo, self.hi, self.h)
        from .indexed_cueq import _prepared
        if radius.is_cuda or _prepared.get():
            torch._assert_async(torch.isfinite(radius).all(), 'radial: finite radii required')
            torch._assert_async((radius >= self.lo).all(), 'radial: radius below table domain')
        elif not bool(torch.isfinite(radius).all()):
            raise ValueError('radial: finite (E,1) radii required')
        if not (radius.is_cuda or _prepared.get()) and bool((radius < self.lo).any()):
            raise ValueError('radial: radius below table domain')
        return reference_lookup(radius, c, self.lo, self.hi, self.h, self.dtype)

    @property
    def interpolation_dtype(self):
        return 'dd32' if self.coefficients.is_cuda and self.dtype == torch.float32 else 'torch.float64'


def reference_lookup(radius, c, lo, hi, h, dtype):
    """FP64 Torch reference and differentiable higher-order backward fallback."""
    r = radius.double().clamp(max=hi)
    u = (r - lo) / h
    index = u[:, 0].floor().long().clamp(max=len(c) - 1)
    t = u - index[:, None]
    coefficients = c[index]
    y = coefficients[:, 5]
    for k in range(4, -1, -1):
        y = y * t + coefficients[:, k]
    return torch.where(radius >= hi, torch.zeros_like(y), y).to(dtype)


class _MixedRadial(torch.autograd.Function):
    @staticmethod
    def forward(ctx, radius, coefficients, high, low, lo, hi, h):
        from .radial_triton import evaluate
        ctx.save_for_backward(radius, coefficients, high, low)
        ctx.domain = lo, hi, h
        output = torch.empty((len(radius), coefficients.shape[2]), device=radius.device, dtype=torch.float32)
        return evaluate(radius, (high, low), lo, hi, h, output)

    @staticmethod
    def backward(ctx, gradient):
        radius, coefficients, high, low = ctx.saved_tensors
        lo, hi, h = ctx.domain
        if torch.is_grad_enabled():
            # create_graph=True (multi-hop Z*(pair) strain lanes): a differentiable
            # first VJP whose radius and cotangent derivatives are fused kernels too.
            dr = _RadialVJP.apply(radius, gradient, coefficients, high, low, lo, hi, h)
        else:
            from .radial_triton import evaluate
            dr = torch.empty(radius.shape, device=radius.device, dtype=radius.dtype)
            evaluate(radius, (high, low), lo, hi, h, dr, gradient)
        return dr, None, None, None, None, None, None


class _RadialVJP(torch.autograd.Function):
    """dr = sum_w g_w W_w'(r), differentiable in r and g without an E x 6 x W gather.

    Its backward uses the fused kernel for W'' (contracted with g) and W' (per
    column). Third and higher orders use the FP64 Torch reference of the same table.
    """
    @staticmethod
    def forward(ctx, radius, gradient, coefficients, high, low, lo, hi, h):
        from .radial_triton import evaluate
        ctx.save_for_backward(radius, gradient, coefficients, high, low)
        ctx.domain = lo, hi, h
        dr = torch.empty(radius.shape, device=radius.device, dtype=radius.dtype)
        return evaluate(radius, (high, low), lo, hi, h, dr, gradient)

    @staticmethod
    def backward(ctx, cotangent):
        radius, gradient, coefficients, high, low = ctx.saved_tensors
        lo, hi, h = ctx.domain
        if torch.is_grad_enabled():
            value = reference_lookup(radius, coefficients, lo, hi, h, torch.float32)
            dr, = torch.autograd.grad(value, radius, gradient, create_graph=True)
            inputs = [x for x, need in ((radius, ctx.needs_input_grad[0]), (gradient, ctx.needs_input_grad[1])) if need]
            grads = iter(torch.autograd.grad(dr, inputs, cotangent, create_graph=True, allow_unused=True))
            return (next(grads) if ctx.needs_input_grad[0] else None,
                    next(grads) if ctx.needs_input_grad[1] else None, None, None, None, None, None, None)
        from .radial_triton import evaluate
        d_radius = d_gradient = None
        if ctx.needs_input_grad[0]:
            d_radius = torch.empty(radius.shape, device=radius.device, dtype=radius.dtype)
            evaluate(radius, (high, low), lo, hi, h, d_radius, gradient, order=2)
            d_radius.mul_(cotangent)
        if ctx.needs_input_grad[1]:
            d_gradient = torch.empty(gradient.shape, device=gradient.device, dtype=gradient.dtype)
            evaluate(radius, (high, low), lo, hi, h, d_gradient, order=1)
            d_gradient.mul_(cotangent.to(d_gradient.dtype))
        return d_radius, d_gradient, None, None, None, None, None, None


#: Table error budget, relative to the largest |W(r)| (resp. |dW/dr|) of a layer over [lo, cutoff].
#: Six times below the FP32 unit roundoff 2**-24 that the mixed network already applies to the
#: radial MLP output, so at FP32 output the table is indistinguishable from the exact MLP.
TABLE_TOLERANCE = 1e-8
#: Dense check: samples per table interval, offset from the Hermite knots where the table is exact.
CHECK_SAMPLES = 4
_CACHE = {}
_CACHE_LIMIT = 2


def _exact_copies(radial, mlp):
    radial, mlp = copy.deepcopy(radial).cpu().double(), copy.deepcopy(mlp).cpu().double()
    for m in (radial, mlp):
        m._forward_pre_hooks.clear()
        m._forward_pre_hooks_with_kwargs.clear()
        m.requires_grad_(False)
    return radial, mlp


def check_table(radial, mlp, coefficients, lo, hi, samples=CHECK_SAMPLES):
    """Compare the table with the exact FP64 radial MLP on a dense grid over [lo, cutoff).

    Values and first radial derivatives (forces) are checked at ``samples`` interior points of
    every interval. Returns max absolute errors and errors relative to the layer's largest
    exact magnitude; ``passed`` applies :data:`TABLE_TOLERANCE` to both relative errors.
    """
    radial, mlp = _exact_copies(radial, mlp)
    intervals = len(coefficients)
    h = (hi - lo) / intervals
    offsets = (torch.arange(samples, dtype=torch.float64) + .5) / samples
    r = (lo + (torch.arange(intervals, dtype=torch.float64)[:, None] + offsets) * h).reshape(-1, 1)
    worst = dict(value_abs=0., value_scale=0., derivative_abs=0., derivative_scale=0.)
    for begin in range(0, len(r), 8192):
        x = r[begin:begin + 8192]

        def exact(t):
            basis, _ = radial(t, None, None, None)
            return mlp(basis)
        # Per-row scalar radius: one forward-mode tangent gives every column's dW/dr.
        y, dy = torch.func.jvp(exact, (x,), (torch.ones_like(x),))
        t, dt = torch.func.jvp(lambda q: reference_lookup(q, coefficients, lo, hi, h, torch.float64),
                               (x,), (torch.ones_like(x),))
        worst['value_abs'] = max(worst['value_abs'], float((t - y).abs().max()))
        worst['derivative_abs'] = max(worst['derivative_abs'], float((dt - dy).abs().max()))
        worst['value_scale'] = max(worst['value_scale'], float(y.abs().max()))
        worst['derivative_scale'] = max(worst['derivative_scale'], float(dy.abs().max()))
    tiny = torch.finfo(torch.float64).tiny
    value_rel = worst['value_abs'] / max(worst['value_scale'], tiny)
    derivative_rel = worst['derivative_abs'] / max(worst['derivative_scale'], tiny)
    return dict(samples=len(r), domain=[lo, hi], reference='exact radial MLP, torch.float64',
                max_abs_error=worst['value_abs'], max_rel_error=value_rel,
                max_abs_derivative_error=worst['derivative_abs'], max_rel_derivative_error=derivative_rel,
                tolerance=TABLE_TOLERANCE,
                passed=bool(value_rel <= TABLE_TOLERANCE and derivative_rel <= TABLE_TOLERANCE))


def tables(model, config):
    """FP64 CPU coefficients and accuracy checks of every layer; cached per model signature."""
    lo, hi = config.get('lo', DEFAULT_LO), float(model.radial_embedding.cutoff_fn.r_max)
    intervals = config.get('intervals', DEFAULT_INTERVALS)
    key = (config['signature'], lo, hi, intervals)
    if key not in _CACHE:
        built = []
        for block in model.interactions:
            c = build_coefficients(model.radial_embedding, block.conv_tp_weights, lo, hi, intervals)
            built.append((c, check_table(model.radial_embedding, block.conv_tp_weights, c, lo, hi)))
        while len(_CACHE) >= _CACHE_LIMIT:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = built
    return _CACHE[key]


def check_summary(checks):
    """Worst-layer accuracy record for plans and load metadata."""
    keys = ('max_abs_error', 'max_rel_error', 'max_abs_derivative_error', 'max_rel_derivative_error')
    summary = {k: max(c[k] for c in checks) for k in keys}
    summary.update(passed=all(c['passed'] for c in checks), tolerance=TABLE_TOLERANCE,
                   samples_per_layer=checks[0]['samples'], domain=checks[0]['domain'],
                   reference=checks[0]['reference'], layers=len(checks))
    return summary


def install_radial(model, config):
    lo, hi = config.get('lo', DEFAULT_LO), float(model.radial_embedding.cutoff_fn.r_max)
    intervals = config.get('intervals', DEFAULT_INTERVALS)
    built = tables(model, config)
    layers = []
    for block, (c, _) in zip(model.interactions, built, strict=True):
        weight = next(block.conv_tp_weights.parameters())
        # A private copy: the cached coefficients must never alias an installed table.
        layers.append(HermiteWeights(c.to(weight.device, copy=True), lo, hi, weight.dtype))
    model.radial_embedding = RadiusEmbedding(model.radial_embedding, lo).eval()
    for block, table in zip(model.interactions, layers, strict=True):
        block.conv_tp_weights = table.eval()
    return dict(signature=config['signature'], intervals=intervals, lo=lo, hi=hi,
                spacing=(hi-lo)/intervals, gpu_qualified=False,
                coefficient_dtype='torch.float64', interpolation_dtype=layers[0].interpolation_dtype,
                higher_order_backward='fused DD32 second order; torch.float64 reference beyond',
                output_dtype=str(layers[0].dtype),
                accuracy_check=check_summary([check for _, check in built]),
                value_bound='h^6 sup|f^(6)|/46080 on each smooth interval; excludes FP roundoff')
