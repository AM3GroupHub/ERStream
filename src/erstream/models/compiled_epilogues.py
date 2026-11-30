# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Opt-in pure elementwise Inductor schedules; no whole-model compilation.

SiLU differential from the differentiable sigmoid rule; the D2 formula is
its analytic derivative. Module installation is a local integration adapter.
"""
import math
import types
from functools import lru_cache

import torch


def primal(x, c, post=1.):
    return (torch.nn.functional.silu(x) * c) * post


def vjp(x, g, c, post=1.):
    s = torch.sigmoid(x)
    return ((g * post) * c) * s * (1 + x * (1 - s))


def double_vjp(x, g, h, c, post=1.):
    # Differentiate the sigmoid rule explicitly: no AOT double backward.
    s = torch.sigmoid(x)
    first = s * (1 + x * (1 - s))
    second = s * (1 - s) * (2 + x * (1 - 2 * s))
    return (((h * g) * post) * c) * second, ((h * c) * first) * post


@lru_cache(None)
def _compiled(phase, dtype=torch.float64):
    fn = (primal, vjp, double_vjp)[phase]
    name = f'{fn.__name__}_{dtype}'
    fn = types.FunctionType(fn.__code__.replace(co_name=name, co_qualname=name), fn.__globals__, argdefs=fn.__defaults__)
    return torch.compile(fn, backend='inductor',
                         fullgraph=True, dynamic=True,
                         options={'triton.cudagraphs': False})


@lru_cache(None)
def _constant(c, device, dtype):
    # Avoid Dynamo specializing and recompiling for each normalized gate value.
    return torch.tensor(c, dtype=dtype, device=device)


# Opaque boundaries let the CPU proxy count compiled calls rather than pretend
# to observe generated machine code. All three are pure elementwise functions.
@torch.library.custom_op('erstream_epilogue::primal', mutates_args=())
def _primal(x: torch.Tensor, c: float, post: float) -> torch.Tensor:
    return _compiled(0, x.dtype)(x.detach(), _constant(c, x.device, x.dtype), _constant(post, x.device, x.dtype))


@_primal.register_fake
def _primal_fake(x, c, post):
    return torch.empty_like(x)


@torch.library.custom_op('erstream_epilogue::vjp', mutates_args=())
def _vjp(x: torch.Tensor, g: torch.Tensor, c: float, post: float) -> torch.Tensor:
    return _compiled(1, x.dtype)(x.detach(), g.detach(), _constant(c, x.device, x.dtype), _constant(post, x.device, x.dtype))


@_vjp.register_fake
def _vjp_fake(x, g, c, post):
    return torch.empty_like(x)


@torch.library.custom_op('erstream_epilogue::double_vjp', mutates_args=())
def _double_vjp(x: torch.Tensor, g: torch.Tensor, h: torch.Tensor, c: float, post: float) -> tuple[torch.Tensor, torch.Tensor]:
    return _compiled(2, x.dtype)(x.detach(), g.detach(), h.detach(), _constant(c, x.device, x.dtype), _constant(post, x.device, x.dtype))


@_double_vjp.register_fake
def _double_vjp_fake(x, g, h, c, post):
    return torch.empty_like(x), torch.empty_like(g)


class _VJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g, c, post):
        ctx.save_for_backward(x, g)
        ctx.c, ctx.post = c, post
        return _vjp(x, g, c, post)

    @staticmethod
    def backward(ctx, h):
        if torch.is_grad_enabled():
            raise ValueError('compiled_epilogues: third-order graph construction unsupported')
        x, g = ctx.saved_tensors
        dx, dg = _double_vjp(x, g, h, ctx.c, ctx.post)
        return dx, dg, None, None


class _Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, c, post):
        ctx.save_for_backward(x)
        ctx.c, ctx.post = c, post
        return _primal(x, c, post)

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors
        return _VJP.apply(x, g, ctx.c, ctx.post), None, None


def gate(x, c, post=1.):
    if (torch._C._are_functorch_transforms_active()
            or torch.autograd.forward_ad.unpack_dual(x).tangent is not None):
        raise ValueError('compiled_epilogues: ordinary reverse AD required; forward AD/vmap unsupported')
    if x.device.type not in ('cpu', 'cuda') or x.dtype not in (torch.float32, torch.float64) or x.ndim != 2:
        raise ValueError('compiled_epilogues: CPU/CUDA FP32/FP64 rank-two activation required')
    # Strided tensors and cotangents are accepted without contiguous copies.
    return _Gate.apply(x, c, post)


def _sites(model, config):
    from e3nn.math import normalize2mom
    if set(config) - {'signature'}:
        raise ValueError('compiled_epilogues: only signature option supported')
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError('compiled_epilogues: frozen eval model required')
    if any(p.dtype != torch.float64 for p in model.parameters()):
        from .precision import assert_mixed
        assert_mixed(model)
    sites = [(n, m) for n, m in model.named_modules() if type(m) is normalize2mom]
    if not sites:
        raise ValueError('compiled_epilogues: Python normalize2mom sites required')
    for name, m in sites:
        if (m.f is not torch.nn.functional.silu or m._is_id
                or not math.isfinite(m.cst) or m.cst <= 0
                or 'forward' in vars(m) or m._forward_hooks or m._forward_pre_hooks):
            raise ValueError(f'compiled_epilogues: unmodified nonidentity normalized SiLU required at {name}')
    return sites


def validate(model, config):
    _sites(model, config)
    from .compiled_chains import validate_chains
    validate_chains(model)


def _forward(self, x):
    if (self.training or self.f is not torch.nn.functional.silu
            or self._is_id or self.cst != self._compiled_constant):
        raise ValueError('compiled_epilogues: frozen normalized SiLU semantics required')
    return gate(x, self._compiled_constant)


def install(model, config, radial_table=False):
    sites = _sites(model, config)
    from .compiled_chains import validate_chains
    validate_chains(model, radial_table)
    for _, module in sites:
        module._compiled_constant = float(module.cst)
        module.forward = types.MethodType(_forward, module)
    from .compiled_chains import install_chains
    chains = install_chains(model, radial_table)
    model._compiled_epilogues = True
    return dict(chains=chains, dtypes=['torch.float32', 'torch.float64'], sites=[n for n, _ in sites], backend='inductor', dynamic=True,
                cudagraphs=False, gpu_qualified=False)


def validate_request(execution_schedule, cuda_graphs):
    # Execution schedules differ only in the long-range solve and output storage; the
    # tile-local compiled epilogues are the same under general and compact.
    if execution_schedule not in ('general', 'compact') or cuda_graphs:
        raise ValueError('compiled_epilogues: cuda_graphs=False required')
