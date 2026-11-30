# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Inference-only FP64 FFT lowering with bounded one-dimensional batches.

Real inputs and inverse spectra are read-only. Only newly owned intermediate
spectra are mutated, after each transform's independent output is available.
Unsupported shapes, dtypes, devices or autograd calls retain native torch FFT.
"""
import ast
from contextlib import contextmanager
import hashlib

import torch


def eligible(value, dim, dtype):
    return (not torch.is_grad_enabled() and value.device.type == 'cuda' and
            value.dtype == dtype and value.ndim in (3, 4) and
            (value.ndim == 3 or value.shape[0] == 1) and dim is not None and
            all(n > 0 for n in value.shape[-3:]) and
            tuple(d % value.ndim for d in dim) == tuple(range(value.ndim-3, value.ndim)))


def rfftn(value, norm='backward', dim=(-3, -2, -1), *, plane_tile=8):
    if plane_tile < 1:
        raise ValueError('FFT plane tile must be positive')
    if not eligible(value, dim, torch.float64):
        return torch.fft.rfftn(value, norm=norm, dim=dim)
    real = value[0] if value.ndim == 4 else value
    nx, ny, nz = real.shape
    spectrum = torch.empty((nx, ny, nz//2+1), dtype=torch.complex128, device=value.device)
    for begin in range(0, nx, plane_tile):
        spectrum[begin:begin+plane_tile].copy_(torch.fft.rfft(real[begin:begin+plane_tile], dim=2, norm=norm))
    # Each plane range is independent of the next range for this axis.
    for begin in range(0, nx, plane_tile):
        region = spectrum[begin:begin+plane_tile]
        region.copy_(torch.fft.fft(region, dim=1, norm=norm))
    for begin in range(0, spectrum.shape[2], plane_tile):
        region = spectrum[:, :, begin:begin+plane_tile]
        region.copy_(torch.fft.fft(region, dim=0, norm=norm))
    return spectrum.unsqueeze(0) if value.ndim == 4 else spectrum


def irfftn(value, s, norm='forward', dim=(-3, -2, -1), *, plane_tile=8):
    if plane_tile < 1:
        raise ValueError('FFT plane tile must be positive')
    if (not eligible(value, dim, torch.complex128) or len(s) != 3 or
            tuple(value.shape[-3:-1]) != tuple(s[:2]) or value.shape[-1] != s[-1]//2+1):
        return torch.fft.irfftn(value, s=s, norm=norm, dim=dim)
    original = value[0] if value.ndim == 4 else value
    # A contiguous view alone could still alias the caller's spectrum.
    spectrum = original.clone(memory_format=torch.contiguous_format)
    nx, ny, nz = s
    for begin in range(0, spectrum.shape[2], plane_tile):
        region = spectrum[:, :, begin:begin+plane_tile]
        region.copy_(torch.fft.ifft(region, dim=0, norm=norm))
    for begin in range(0, nx, plane_tile):
        region = spectrum[begin:begin+plane_tile]
        region.copy_(torch.fft.ifft(region, dim=1, norm=norm))
    real = torch.empty((nx, ny, nz), dtype=torch.float64, device=value.device)
    for begin in range(0, nx, plane_tile):
        real[begin:begin+plane_tile].copy_(torch.fft.irfft(spectrum[begin:begin+plane_tile], n=nz, dim=2, norm=norm))
    return real.unsqueeze(0) if value.ndim == 4 else real


@contextmanager
def bounded_pme_fft(plane_tile=8):
    """Lower only the guarded PME program; never patch global torch FFT APIs."""
    if plane_tile < 1:
        raise ValueError('FFT plane tile must be positive')
    from erstream.backends.dpa4c.runtime_ops import sto_pme_plan as planner
    original = planner.lower_lifetimes
    record = dict(plane_tile=plane_tile, programs=[], forward_calls=0, inverse_calls=0)

    def forward(*args, **kwargs):
        record['forward_calls'] += 1
        return rfftn(*args, **kwargs, plane_tile=plane_tile)

    def inverse(*args, **kwargs):
        record['inverse_calls'] += 1
        return irfftn(*args, **kwargs, plane_tile=plane_tile)

    def lower(function, output):
        compiled, provenance = original(function, output)
        source = output.read_text()
        tree = ast.parse(source)
        found = []
        class Rewrite(ast.NodeTransformer):
            def visit_Call(self, node):
                self.generic_visit(node)
                name = ast.unparse(node.func)
                if name in ('torch.fft.rfftn', 'torch.fft.irfftn'):
                    found.append(name)
                    node.func = ast.Name(id='bounded_forward' if name.endswith('.rfftn') else 'bounded_inverse', ctx=ast.Load())
                return node
        tree = Rewrite().visit(tree)
        assert sorted(found) == ['torch.fft.irfftn', 'torch.fft.rfftn']
        ast.fix_missing_locations(tree)
        lowered = ast.unparse(tree) + '\n'
        generated = output.with_name('pme_bounded_fft.py')
        generated.write_text(lowered)
        namespace = dict(compiled.__globals__, bounded_forward=forward, bounded_inverse=inverse)
        exec(compile(lowered, str(generated), 'exec'), namespace)
        provenance.update(native_lowered_sha256=provenance['lowered_sha256'],
            lowered_sha256=hashlib.sha256(lowered.encode()).hexdigest(),
            bounded_fft_plane_tile=plane_tile, bounded_source=str(generated))
        record['programs'].append(dict(source=str(generated), sha256=provenance['lowered_sha256']))
        return namespace[function.__name__], provenance

    planner.lower_lifetimes = lower
    try:
        yield record
    finally:
        planner.lower_lifetimes = original
