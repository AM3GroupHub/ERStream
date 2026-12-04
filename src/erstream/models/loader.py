# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""One precision and checkpoint policy for the parent and every worker."""
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from importlib import import_module

import torch

from erstream.backends.registry import BACKENDS, resolve_model


@dataclass(frozen=True)
class ModelSpec:
    path: str
    precision: str = 'mixed'
    cueq: bool | None = None
    head: str | int | None = None
    kernels: dict | str | None = None
    family: str = 'auto'
    backend_options: dict = field(default_factory=dict)

    def as_dict(self):
        return asdict(self)

    def load(self, device):
        return load_model(**self.as_dict(), device=device)


def load_model(path, precision='mixed', cueq=None, device='cuda:0', head=None, kernels=None, family='auto', backend_options=None):
    path, family = resolve_model(path, family)
    if backend_options and family == 'mace':
        raise ValueError(f'{family} does not accept backend_options in this build')
    if family != 'mace' and kernels is not None:
        raise ValueError('DPA rejects MACE-only kernels options')
    module, name = BACKENDS[family].split(':')
    loader = getattr(import_module(module), name)
    if family == 'mace':
        from erstream.backends.session import hook_ownership
        transforms = {}
        if kernels is not None:
            transforms['kernels'] = kernels
        with hook_ownership('mace'):
            engine, metadata = loader(path, precision=precision, cueq=True if cueq is None else cueq, device=device, head=head, **transforms)
    else:
        engine, metadata = loader(path, precision=precision, cueq=cueq, device=device, head=head,
                                  backend_options=backend_options)
    return engine, dict(metadata, model_family=family)


@contextmanager
def _fp64_without_tf32():
    """Use FP64 defaults and IEEE matmuls while loading; restore the caller's settings afterwards."""
    saved = (torch.get_default_dtype(), torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.set_default_dtype(torch.float64)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.set_default_dtype(saved[0])
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved[1:]


def _load_mace(*args, **kwargs):
    with _fp64_without_tf32():
        return _build_mace(*args, **kwargs)


def _build_mace(path, precision='mixed', cueq=True, device='cuda:0', head=None, kernels=None):
    from erstream.compat import check_mace_er
    from erstream.compat.checkpoint import load_checkpoint
    from erstream.models.precision import (
        normalize_fp32, assert_fp32, normalize_mixed, assert_mixed, mixed_boundaries, dtype_counts, PROTECTED, BACKBONE, protected_kernel_modules,
        fp64_clebsch_gordan,
    )
    if precision not in ('mixed', 'fp64', 'fp32'):
        raise ValueError('precision must be mixed, fp64 or fp32 (experimental)')
    if precision == 'fp32' and kernels not in (None, {}, 'none'):
        raise ValueError('experimental fp32 does not support kernels yet')
    check_mace_er()
    from mace_er.cueq import is_cueq, rebuild, to_cueq
    from mace_er.nvalchemi.model_api import EngineModel

    model = load_checkpoint(str(path), device)
    stored_backbone = next(model.node_embedding.parameters()).dtype
    stored_counts = dtype_counts(model)
    derived = precision in ('mixed', 'fp32') and stored_backbone == torch.float64
    if precision == 'fp32':
        model = normalize_fp32(model)
    if precision == 'mixed':
        model = normalize_mixed(model)
    if precision == 'fp64':
        model = model.double()
    protected = {name: getattr(model, name) for name in PROTECTED if hasattr(model, name)} if precision == 'mixed' else {}
    root_buffers = {k: v.clone() for k, v in model.named_buffers(recurse=False)} if precision == 'mixed' else {}
    fp32_lr_term = getattr(model, 'long_range_energy', None) if precision == 'fp32' else None
    with fp64_clebsch_gordan():
        if cueq:
            model = to_cueq(model, device)
        elif is_cueq(model):
            model = rebuild(model, device=device)
    if precision == 'mixed':
        # Conversion/rebuild can create floating graph constants in the
        # default FP64 dtype, including non-scalar buffers that promote FP32
        # products. Normalize the entire backbone, then restore protected
        # state from before conversion without rounding it.
        for name in BACKBONE:
            child = getattr(model, name, None)
            if child is not None:
                child.float()
        # Converters may reconstruct heads in the backbone dtype. Retain the
        # normalized protected modules and root state without rounding them.
        for name, module in protected.items():
            setattr(model, name, module)
        for name, value in root_buffers.items():
            setattr(model, name, value)
        mixed_boundaries(model)
        assert_mixed(model)
    if precision == 'fp32':
        # Converters reconstruct constants in the network dtype. Keep the
        # original FP64 electrostatic term without a rounding round trip.
        if fp32_lr_term is not None:
            model.long_range_energy = fp32_lr_term
        model = normalize_fp32(model)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    from .kernels import apply_kernels, resolve_kernels
    kernels, kernels_defaulted, kernels_record = resolve_kernels(model, precision, kernels, head=head)
    base_signature = None
    if kernels_defaulted:
        from .kernels import model_signature
        base_signature = model_signature(model)
    kernel_metadata = apply_kernels(model, kernels) if kernels else {}
    if base_signature is not None:
        # Signatures keep describing the frozen base model (see model_signature).
        object.__setattr__(model, '_erstream_base_signature', base_signature)
    if precision == 'mixed':
        assert_mixed(model)
    if precision == 'fp32':
        assert_fp32(model)
    engine = EngineModel(model, head=head)
    metadata = dict(long_range=engine.has_long_range,
                    no_long_range_reason=None if engine.has_long_range else engine.no_long_range_reason,
                    alpha_inverse_A=float(model.lr_settings.alpha) if engine.has_long_range else None,
                    atomic_numbers=[int(z) for z in model.atomic_numbers], precision=precision,
                    head=engine.head_name, precision_policy=dict(derived_from_fp64=derived,
                        stored_backbone_dtype=str(stored_backbone), stored_dtype_counts=stored_counts,
                        resolved_dtype_counts=dtype_counts(model), policy='fp32-backbone-fp64-protected-root' if precision == 'mixed' else 'fp64',
                        backbone_dtype=str(next(model.node_embedding.parameters()).dtype),
                        readout_dtype=str(next(model.readouts.parameters()).dtype),
                        protected_dtype='torch.float64',
                        geometry_dtype='torch.float64', long_range_dtype='torch.float64'))
    if precision == 'fp32':
        metadata['precision_policy'].update(
            policy='experimental-fp32-network-fp64-electrostatics-reductions',
            experimental=True, network='fp32', readouts='fp32', long_range='fp64',
            reductions='fp64')
        metadata['precision_policy'].pop('protected_dtype')
    if 'radial' in kernel_metadata:
        metadata['precision_policy']['kernel_constant_dtype'] = 'torch.float64'
        metadata['precision_policy']['protected_kernel_modules'] = {
            name: dict(state_dtype='torch.float64', interpolation_dtype=module.interpolation_dtype, output_dtype=str(module.dtype))
            for name, module in protected_kernel_modules(model).items()}
        metadata['precision_policy']['policy'] += '+fp64-hermite-constants'
    metadata['kernels'] = kernel_metadata
    metadata['kernels_config'] = kernels
    metadata['kernels_defaulted'] = kernels_defaulted
    metadata['kernels_default'] = kernels_record
    return engine, metadata
