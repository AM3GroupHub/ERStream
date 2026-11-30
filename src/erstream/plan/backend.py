# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Family-specific planning behind a shared report and build interface.

Do not transfer MACE halo/memory coefficients into DPA execution. Unknown DPA
costs remain unknown; measured admission uses its exact-key resource pipeline.
"""
from typing import Protocol


class PlanProvider(Protocol):
    family: str
    def plan(self, cfg, atoms) -> dict: ...
    def build(self, path, atoms, **options): ...


class MACEProvider:
    family = 'mace'

    def plan(self, cfg, atoms):
        # Existing resource/memory/speed orchestration is preserved intact.
        from erstream.cli import _print_mace_plan
        return _print_mace_plan(cfg, atoms)

    def build(self, path, atoms, **options):
        from erstream.evaluator import _build_mace_evaluator
        return _build_mace_evaluator(path, atoms, **options)


class DPAProvider:
    family = 'dpa4c'

    def plan(self, cfg, atoms):
        from erstream.backends.registry import resolve_model
        from erstream.backends.dpa4c.backend import describe_plan, validate_options, load_model
        options = dict(cfg['evaluator'])
        options['dpa4c']=dict(options.get('dpa4c',{}))
        options['dpa4c'].setdefault('md_timestep_fs',cfg.get('run',{}).get('dt_fs',1.0))
        validate_options(options, atoms=atoms, mode=cfg.get('run',{}).get('mode','nvt'))
        path, _ = resolve_model(cfg['model'], self.family)
        # Model reconstruction is CPU-only here. No native library loading,
        # graph creation, compilation, or GPU capacity claim belongs to plan.
        _, metadata = load_model(path, device='cpu', precision=options.get('precision','mixed'),
            head=options.get('head'), backend_options=options.get('dpa4c'))
        return describe_plan(path, atoms, options, metadata=metadata)

    def build(self, path, atoms, **options):
        from erstream.backends.dpa4c.backend import create_evaluator
        return create_evaluator(path, atoms, **options)


def provider_for(family):
    if family == 'mace':
        return MACEProvider()
    if family == 'dpa4c':
        return DPAProvider()
    raise ValueError('planning requires a resolved model family')
