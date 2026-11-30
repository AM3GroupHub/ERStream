# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Small explicit-derivative subgraphs around unchanged library contractions.

Integration call sites for the owned-node and centered tape schedules. Radial D1/D2 below are local analytic derivatives of the native
Bessel/polynomial expression.
"""
import math
import operator
import types
from functools import lru_cache

import torch


def envelope_jet(x, denominator, lower, width, order):
    """Edge-log prefix, with local analytic clamp/log derivatives.
    """
    raw_t = (x / denominator - lower) / width
    t = raw_t.clamp(0., 1.)
    poly = t*t*t*(t*(6.*t-15.)+10.)
    value = poly.clamp(0., 1.)
    positive = value > 0
    safe = torch.where(positive, value, torch.ones_like(value))
    if order == 0:
        return torch.where(positive, safe.log(), -torch.inf)
    active = positive & (raw_t >= 0) & (raw_t <= 1) & (poly >= 0) & (poly <= 1)
    step = 1 / (denominator * width)
    first = 30*t*t*(t-1)**2 * step
    if order == 1:
        return torch.where(active, first / safe, 0.)
    second = 60*t*(2*t*t-3*t+1) * step**2
    return torch.where(active, second / safe - (first / safe)**2, 0.)


def radial_jet(x, weights, prefactor, radius, p, order):
    """Native Bessel times cutoff, with explicit first/second derivatives."""
    if p == -1:  # Edge-log envelope family; same explicit unary D1/D2 adapter.
        return envelope_jet(x, weights, prefactor, radius, order)
    t = x / radius
    a, b, c = (p + 1.) * (p + 2.) / 2., p * (p + 2.), p * (p + 1.) / 2.
    env = (1. - a * t**p + b * t**(p + 1) - c * t**(p + 2)) * (x < radius)
    sn, cs = torch.sin(weights * x), torch.cos(weights * x)
    value = prefactor * (sn / x)
    if order == 0:
        return value * env
    e1 = (-a*p*t**(p-1) + b*(p+1)*t**p - c*(p+2)*t**(p+1)) / radius * (x < radius)
    v1 = prefactor * (weights * cs / x - sn / x**2)
    if order == 1:
        return v1 * env + value * e1
    e2 = (-a*p*(p-1)*t**(p-2) + b*(p+1)*p*t**(p-1)
          - c*(p+2)*(p+1)*t**p) / radius**2 * (x < radius)
    v2 = prefactor * (-weights**2 * sn / x - 2*weights*cs / x**2 + 2*sn / x**3)
    return v2 * env + 2*v1*e1 + value*e2


def _radial_primal(x, w, f, r, p):
    return radial_jet(x, w, f, r, p, 0)


def _radial_vjp(x, g, w, f, r, p):
    return (g * radial_jet(x, w, f, r, p, 1)).sum(dim=1, keepdim=True).to(x.dtype)


def _radial_d2(x, g, h, w, f, r, p):
    return ((g * h * radial_jet(x, w, f, r, p, 2)).sum(dim=1, keepdim=True).to(x.dtype),
            h * radial_jet(x, w, f, r, p, 1))


def _affine_primal(x, scale, shift):
    return scale * x + shift


@lru_cache(None)
def _compiled(kind, dtype, layout=()):
    fn = (_radial_primal, _radial_vjp, _radial_d2, _affine_primal)[kind]
    name = f'{fn.__name__}_{dtype}_{layout}'
    fn = types.FunctionType(fn.__code__.replace(co_name=name, co_qualname=name), fn.__globals__, argdefs=fn.__defaults__)
    return torch.compile(fn, backend='inductor', fullgraph=True, dynamic=True,
                         options={'triton.cudagraphs': False})


@torch.library.custom_op('erstream_chain::radial', mutates_args=())
def _radial(x: torch.Tensor, w: torch.Tensor, f: torch.Tensor, r: torch.Tensor, p: int) -> torch.Tensor:
    return _compiled(0, x.dtype)(x.detach(), w, f, r, p)


@_radial.register_fake
def _radial_fake(x, w, f, r, p):
    return (torch.empty_like(x, dtype=torch.promote_types(x.dtype, w.dtype))
            if p == -1 else x.new_empty((x.shape[0], w.numel())))


@torch.library.custom_op('erstream_chain::radial_vjp', mutates_args=())
def _rvjp(x: torch.Tensor, g: torch.Tensor, w: torch.Tensor, f: torch.Tensor, r: torch.Tensor, p: int) -> torch.Tensor:
    return _compiled(1, x.dtype)(x.detach(), g.detach(), w, f, r, p)


@_rvjp.register_fake
def _rvjp_fake(x, g, w, f, r, p):
    return torch.empty_like(x)


@torch.library.custom_op('erstream_chain::radial_d2', mutates_args=())
def _rd2(x: torch.Tensor, g: torch.Tensor, h: torch.Tensor, w: torch.Tensor, f: torch.Tensor,
         r: torch.Tensor, p: int) -> tuple[torch.Tensor, torch.Tensor]:
    return _compiled(2, x.dtype)(x.detach(), g.detach(), h.detach(), w, f, r, p)


@_rd2.register_fake
def _rd2_fake(x, g, h, w, f, r, p):
    return torch.empty_like(x), torch.empty_like(g)


@torch.library.custom_op('erstream_chain::affine', mutates_args=())
def _affine(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    from .compiled_layout import affine_layout
    layout = affine_layout(x, scale, shift)
    return _compiled(3, x.dtype, layout)(x.detach(), scale, shift)


@_affine.register_fake
def _affine_fake(x, scale, shift):
    return torch.empty_like(x)


class _RadialVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g, w, f, r, p):
        ctx.save_for_backward(x, g, w, f, r)
        ctx.p = p
        return _rvjp(x, g, w, f, r, p)

    @staticmethod
    def backward(ctx, h):
        if torch.is_grad_enabled():
            raise ValueError('compiled_epilogues: third-order graph construction unsupported')
        x, g, w, f, r = ctx.saved_tensors
        dx, dg = _rd2(x, g, h, w, f, r, ctx.p)
        return dx, dg, None, None, None, None


class _Radial(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, f, r, p):
        ctx.save_for_backward(x, w, f, r)
        ctx.p = p
        return _radial(x, w, f, r, p)

    @staticmethod
    def backward(ctx, g):
        x, w, f, r = ctx.saved_tensors
        return _RadialVJP.apply(x, g, w, f, r, ctx.p), None, None, None, None


class _Affine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, shift):
        ctx.save_for_backward(scale)
        return _affine(x, scale, shift)

    @staticmethod
    def backward(ctx, g):
        scale, = ctx.saved_tensors
        # Linear derivative: no saved activation, D2 zero fill, or copy.
        return _Affine.apply(g, scale, _scalar(0., g.dtype, g.device)), None, None


def _check(x):
    if (x.device.type not in ('cpu', 'cuda') or x.dtype not in (torch.float32, torch.float64)
            or torch._C._are_functorch_transforms_active()
            or torch.autograd.forward_ad.unpack_dual(x).tangent is not None):
        raise ValueError('compiled_epilogues: CPU/CUDA FP32/FP64 ordinary reverse AD required')


def affine(x, scale, shift):
    _check(x)
    if (scale.requires_grad or shift.requires_grad or scale.dtype != x.dtype or shift.dtype != x.dtype
            or scale.device != x.device or shift.device != x.device):
        raise ValueError('compiled_epilogues: frozen same-device same-dtype affine constants required')
    if ((scale.ndim and scale.shape != x.shape) or (shift.ndim and shift.shape != x.shape)):
        raise ValueError('compiled_epilogues: affine constants must be scalar or match the activation shape')
    return _Affine.apply(x, scale, shift)


@lru_cache(None)
def _scalar(value, dtype, device):
    return torch.tensor(value, dtype=dtype, device=device)


def scale(x, value):
    return affine(x, _scalar(value, x.dtype, x.device), _scalar(0., x.dtype, x.device))


def _radial_forward(self, lengths, node_attrs, edge_index, atomic_numbers):
    _check(lengths)
    if lengths.ndim != 2 or lengths.shape[1] != 1:
        raise ValueError('compiled_epilogues: radial lengths (E,1) required')
    return _Radial.apply(lengths, self.bessel_fn.bessel_weights, self.bessel_fn.prefactor,
                         self.cutoff_fn.r_max, self._compiled_p), None


def _envelope_forward(self, lengths, node_attrs, edge_index):
    bounds = self.lr_charge_envelope
    z = self.atomic_numbers[node_attrs.argmax(dim=1)]
    radius = self.lr_covalent_radii[z]
    sender, receiver = edge_index[0], edge_index[1]
    denominator = (radius[sender] + radius[receiver]).reshape(-1, 1)
    x = lengths.reshape(-1, 1)
    _check(x)
    logs = _Radial.apply(x, denominator, bounds[0], bounds[1]-bounds[0], -1).reshape(-1)
    # The reduction needs zero initialization; untouched receivers must stay one.
    return torch.exp(torch.zeros(node_attrs.shape[0], dtype=logs.dtype, device=logs.device)
                     .index_add_(0, receiver, logs))


def _scale_shift_forward(self, x, head):
    return affine(x, torch.atleast_1d(self.scale)[head], torch.atleast_1d(self.shift)[head])


def _mlp_forward(self, x):
    # Keep both native multiply stages; compilation may differ at roundoff level.
    from .compiled_epilogues import gate
    return gate(x @ self._compiled_weight, float(self.act.cst), self.var_out**.5)


def _product_graph(linear):
    """Regenerate the library graph verbatim, replace only scalar scaling nodes.

    The product stage retains the library contraction.
    """
    from e3nn.o3._linear import _codegen_linear
    graph, nw, nb = _codegen_linear(linear.irreps_in, linear.irreps_out, linear.instructions,
                                    None, None, shared_weights=linear.shared_weights,
                                    optimize_einsums=linear._optimize_einsums)
    if (nw != linear.weight_numel or nb != linear.bias_numel
            or torch.jit.script(graph).code != linear._compiled_main.code):
        raise ValueError('compiled_epilogues: exactly regenerable e3nn product linear graph required')
    count = 0
    for node in graph.graph.nodes:
        if node.op == 'call_function' and node.target is operator.mul and isinstance(node.args[1], (int, float)):
            node.target = scale
            count += 1
    graph.recompile()
    return graph, count


def validate_chains(model, radial_table=False):
    """``radial_table``: radial tables replaced the radial basis and MLP; only the other chains remain."""
    from mace.modules.blocks import RadialEmbeddingBlock, ScaleShiftBlock
    from mace.modules.radial import BesselBasis, PolynomialCutoff
    from e3nn import o3
    radial = model.radial_embedding
    if radial_table:
        from .radial_lookup import RadiusEmbedding
        if type(radial) is not RadiusEmbedding:
            raise ValueError('compiled_epilogues: installed radial tables expected')
    elif (type(radial) is not RadialEmbeddingBlock or type(radial.bessel_fn) is not BesselBasis
            or type(radial.cutoff_fn) is not PolynomialCutoff or hasattr(radial, 'distance_transform')
            or not getattr(radial, 'apply_cutoff', True) or int(radial.cutoff_fn.p) < 2):
        raise ValueError('compiled_epilogues: Bessel radial with polynomial p>=2, applied cutoff, no transform required')
    if type(model.scale_shift) is not ScaleShiftBlock:
        raise ValueError('compiled_epilogues: native ScaleShiftBlock required')
    for name, module in [('radial_embedding', radial), ('scale_shift', model.scale_shift)][radial_table:]:
        if 'forward' in vars(module) or module._forward_hooks:
            raise ValueError(f'compiled_epilogues: unmodified {name} required')
    from e3nn.nn._fc import _Layer
    for name, module in model.named_modules():
        if type(module) is _Layer and module.act is not None:
            if ('forward' in vars(module) or module._forward_hooks or module._forward_pre_hooks
                    or not math.isfinite(module.var_out) or module.var_out <= 0
                    or not math.isfinite(module.var_in) or module.var_in <= 0):
                raise ValueError(f'compiled_epilogues: native radial MLP with positive finite variance required at {name}')
    for child in () if radial_table else (radial.bessel_fn, radial.cutoff_fn):
        if 'forward' in vars(child) or child._forward_hooks or child._forward_pre_hooks:
            raise ValueError('compiled_epilogues: unmodified Bessel/cutoff children required')
    if 'envelope_factors' in vars(model):
        raise ValueError('compiled_epilogues: native charge envelope required')
    for product in model.products:
        # cuEq scaling remains inside the library kernel, never substituted.
        if type(product.linear) is o3.Linear:
            _product_graph(product.linear)
        else:
            try:
                from cuequivariance_torch import Linear as CuEqLinear
            except ImportError as exc:
                raise ValueError('compiled_epilogues: native e3nn or cuEq product linear required') from exc
            if type(product.linear) is not CuEqLinear:
                raise ValueError('compiled_epilogues: native e3nn or cuEq product linear required')


def install_chains(model, radial_table=False):
    validate_chains(model, radial_table)
    from e3nn.nn._fc import _Layer
    if not radial_table:
        radial = model.radial_embedding
        radial._compiled_p = int(radial.cutoff_fn.p)
        radial.forward = types.MethodType(_radial_forward, radial)
    model.scale_shift.forward = types.MethodType(_scale_shift_forward, model.scale_shift)
    envelope = getattr(model, 'lr_charge_envelope', None) is not None
    if envelope:
        model.envelope_factors = types.MethodType(_envelope_forward, model)
    mlps = []
    for name, module in model.named_modules():
        if type(module) is _Layer and module.act is not None:
            if not math.isfinite(module.var_out) or module.var_out <= 0:
                raise ValueError('compiled_epilogues: positive finite radial MLP variance required')
            module.register_buffer('_compiled_weight',
                                   (module.weight / (module.h_in * module.var_in)**.5).detach(),
                                   persistent=False)
            module.forward = types.MethodType(_mlp_forward, module)
            mlps.append(name)
    from e3nn import o3
    products = 0
    for product in model.products:
        if type(product.linear) is o3.Linear:
            graph, count = _product_graph(product.linear)
            product.linear._compiled_main = graph
            products += count
    return dict(radial='radial tables' if radial_table else True, charge_envelope=envelope, scale_shift=True, radial_mlp=mlps, product_scaling_nodes=products,
                cueq_product_scaling='retained inside native library')
