# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Checkpoint-bound optional kernels: defaults for mixed precision, explicit mappings otherwise.

The digest is computed after precision/conversion and before either transform.
It covers cutoff, basis count, all state bytes, module classes and extra_repr,
and does not depend on the device.
"""
import hashlib
import json

import torch


def _semantic_attributes(module):
    primitive = (str, int, float, bool, type(None))
    result = {}
    for name, value in vars(module).items():
        if name.startswith('_'):
            continue
        if isinstance(value, primitive):
            result[name] = value
        elif isinstance(value, (list, tuple)) and all(isinstance(v, primitive) for v in value):
            result[name] = list(value)
        elif name in ('f', 'act') and callable(value) and not isinstance(value, torch.nn.Module):
            result[name] = (getattr(value, '__module__', ''), getattr(value, '__qualname__', type(value).__name__))
    return result


def _description(module):
    # PyTorch's own text for these containers names the device (cuda:0, cuda:1, ...). Use the entry names in
    # order instead; the state covers each entry's shape, dtype and bytes. Other descriptions are kept.
    describe = type(module).extra_repr
    if describe is torch.nn.ParameterDict.extra_repr:
        return str(list(module.keys()))
    if describe is torch.nn.ParameterList.extra_repr:
        return str(len(module))
    return module.extra_repr()


def model_signature(model):
    """Return the signature to explicitly authorize for this resolved model.

    When the loader applied default kernels, the signature of the frozen base
    model (before any kernel replaced modules) is reported, so callers can still
    authorize explicit kernels from a default-loaded engine.
    """
    base = getattr(model, '_erstream_base_signature', None)
    if base is not None:
        return base
    h = hashlib.sha256()
    h.update(json.dumps([(n, type(m).__module__, type(m).__qualname__, _description(m), _semantic_attributes(m))
                         for n, m in model.named_modules()]).encode())
    for name, tensor in sorted(model.state_dict().items()):
        t = tensor.detach().cpu().contiguous()
        h.update(str((name, tuple(t.shape), str(t.dtype))).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


#: Z*(pair) methods with radial tables on by default. On an RTX 5090 (1,536,000 water atoms,
#: Z*(pair) every step) tables cut MACE-ER-T1 (one_hop) step time and peak memory by 29%;
#: MACE-ER-T2 (multi_hop) gains no speed (27.10 vs 27.30 s/step), so it keeps the native MLP.
RADIAL_DEFAULT_METHODS = ('one_hop',)


def zstar_method(model, head=None):
    """Architecture Z*(pair) method of a loaded MACE model (see core.pair.method)."""
    from mace_er.nvalchemi.model_api import EngineModel
    from erstream.core.pair.method import architecture
    return architecture(EngineModel(model, head=head))[0]


def default_kernels(model, precision, method):
    """Default kernels for a frozen, converted model and the recorded decision.

    Returns ``(config, record)``. Mixed precision only (FP64 is the reference and
    experimental FP32 keeps none). ``radial`` applies when the resolved Z*(pair)
    ``method`` is in :data:`RADIAL_DEFAULT_METHODS`, the checkpoint's radial basis
    and MLP are eligible and the FP64 table passes its load-time accuracy check
    against the exact radial MLP; ``compiled_epilogues`` applies to eligible
    two-interaction models. Each kernel's own validator decides eligibility.
    """
    record = dict(radial=None, compiled_epilogues=None, zstar_method=method)
    if precision != 'mixed':
        return {}, dict(reason=f'precision={precision}: no default kernels (mixed precision only)')
    signature = model_signature(model)
    config = {}
    from .radial_lookup import DEFAULT_INTERVALS, DEFAULT_LO, validate_radial, tables, check_summary
    radial = dict(signature=signature, intervals=DEFAULT_INTERVALS, lo=DEFAULT_LO)
    try:
        validate_radial(model, radial)
    except ValueError as exc:
        record['radial'] = f'ineligible: {exc}'
    else:
        if method not in RADIAL_DEFAULT_METHODS:
            record['radial'] = (f'off by default for the {method} Z*(pair) method (no measured speed gain); '
                                'enable explicitly with kernels')
    if record['radial'] is None:
        check = check_summary([c for _, c in tables(model, radial)])
        record['radial_accuracy_check'] = check
        if check['passed']:
            config['radial'] = radial
            record['radial'] = 'applied: table passed the accuracy check'
        else:
            record['radial'] = (f"not applied: table error (value {check['max_rel_error']:.3g}, derivative "
                                f"{check['max_rel_derivative_error']:.3g}) exceeds tolerance {check['tolerance']:.0e}")
    from .compiled_epilogues import validate
    if len(getattr(model, 'interactions', ())) != 2:
        record['compiled_epilogues'] = 'ineligible: two interaction layers required'
    else:
        try:
            validate(model, {})
        except ValueError as exc:
            record['compiled_epilogues'] = f'ineligible: {exc}'
        else:
            config['compiled_epilogues'] = {'signature': signature}
            record['compiled_epilogues'] = 'applied'
    record['reason'] = ('eligible mixed model: ' + ', '.join(config)) if config else 'model ineligible for default kernels'
    return config, record


def resolve_kernels(model, precision, options, method=None, head=None):
    """Resolve defaults after precision/cuEq conversion and freezing.

    Returns ``(config, defaulted, record)``. Explicit mappings are never
    augmented. {} and 'none' opt out; ``None`` selects :func:`default_kernels`
    for the resolved Z*(pair) ``method`` (default: the model architecture's).
    ``head`` is required for multi-head models, as in ``load_model``.
    """
    if isinstance(options, str) and options == 'none':
        return {}, False, dict(reason='kernels disabled (none)')
    if options is not None:
        if not isinstance(options, dict):
            raise ValueError('kernels requires an option mapping or "none"')
        return options, False, dict(reason='explicit kernels' if options else 'kernels disabled ({})')
    if precision != 'mixed':
        return {}, False, dict(reason=f'precision={precision}: no default kernels (mixed precision only)')
    config, record = default_kernels(model, precision, method or zstar_method(model, head))
    return config, bool(config), record


def apply_kernels(model, options):
    """Validate all requests before replacing modules; defaults leave model intact."""
    from .indexed_cueq import install_indexed, validate_indexed
    from .radial_lookup import install_radial, validate_radial
    from .segment_sum import install_segment, validate_segment
    from erstream.core.pair.options import KERNEL_OPTIONS
    if not isinstance(options, dict) or set(options) - set(KERNEL_OPTIONS):
        raise ValueError('kernels requires ' + '/'.join(KERNEL_OPTIONS) + ' mappings')
    signature = model_signature(model)
    for name, config in options.items():
        if not isinstance(config, dict) or config.get('signature') != signature:
            raise ValueError(f'{name}: frozen model signature mismatch (resolved {signature})')
        if name == 'compiled_epilogues':
            from .compiled_epilogues import validate
            validate(model, config)
        elif name == 'radial':
            validate_radial(model, config)
        elif name == 'indexed':
            validate_indexed(model, config)
        else:
            validate_segment(model, config)
    # Radial tables must be built from the unmodified checkpoint modules.
    report = {}
    if 'radial' in options:
        report['radial'] = install_radial(model, options['radial'])
    if 'indexed' in options:
        report['indexed'] = install_indexed(model, options['indexed'])
    # Compiled chains add buffers: install before segment's frozen-state stamp.
    if 'compiled_epilogues' in options:
        from .compiled_epilogues import install
        # With radial tables the radial basis/MLP chains no longer exist: the table owns them.
        report['compiled_epilogues'] = install(model, options['compiled_epilogues'], radial_table='radial' in options)
    if 'segment_sum' in options:
        report['segment_sum'] = install_segment(model, options['segment_sum'], indexed='indexed' in options)
    return report
