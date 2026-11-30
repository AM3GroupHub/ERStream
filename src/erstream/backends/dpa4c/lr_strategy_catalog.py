# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Generate bounded native candidates from structural ABI capabilities.

Catalog entries are source-verified artifacts, not measured plans. Their shared
semantic key enables future matched trials; original native-key receipts are
never rekeyed. Actual model eligibility is checked by each lowering before any
numerical dispatch.
"""
from dataclasses import dataclass
import hashlib
from pathlib import Path

from .build import read_native_record
from .config import resolve_config, validate_tile_recipe
from .compat.toolkit_ops import profile_identity, REGISTRY
from .lr_cuda_backend import CudaInferenceLowering
from .lr_strategy_family import dpa4c_bec_family_sha256
from .lr_streamed_backend import StreamedCudaInferenceLowering


@dataclass(frozen=True)
class NativeArtifact:
    build: Path
    readout_build: Path | None = None


@dataclass
class NativeStrategy:
    name: str
    lowering: object
    recipe: dict
    source_sha256: dict


def _verify_artifact(root, build_path):
    directory = Path(build_path).resolve()
    if not directory.is_relative_to(root):
        raise ValueError('native artifact escapes source root')
    manifest = directory / 'build.json'
    build = read_native_record(directory)
    if build.get('status') != 'built':
        raise ValueError('native artifact is not built')
    entries = build.get('candidate_sha256', build.get('source_sha256'))
    if not entries:
        raise ValueError('native artifact lacks source identities')
    paths = [(directory / name, digest) for name, digest in entries.items()]
    paths.append((Path(build['library']), build['library_sha256']))
    sources = {str(manifest.relative_to(root)): hashlib.sha256(manifest.read_bytes()).hexdigest()}
    for path, expected in paths:
        path = path.resolve()
        if not path.is_relative_to(directory) or not path.is_file():
            raise ValueError('missing or escaping native source/library')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError('native source/library identity changed')
        sources[str(path.relative_to(root))] = digest
    return build, sources


def generate_native_strategies(evaluator, artifacts, *, architecture,
                               source_root, environment, output, max_candidates=4, config=None):
    """Enumerate verified retained/streamed schedules, without assigning costs.

    The caller supplies a finite artifact catalog. Selection is based on native
    flags and GPU architecture, never species or material labels. Model and
    workload guards remain mandatory at preflight/activation. Rejected entries
    are retained in the returned audit; unknown models receive no admission.
    """
    config = resolve_config(config)
    root = Path(source_root).resolve()
    artifacts = list(artifacts)
    if max_candidates < 1 or len(artifacts) > max_candidates:
        raise ValueError('native candidate budget exceeded')
    strategies, rejected, identities = [], [], set()
    for entry in artifacts:
        try:
            build, sources = _verify_artifact(root, entry.build)
            # Bind config methods and generated-schedule dependencies, not only
            # native code. Real source workspaces materialize these logical paths.
            package = Path(__file__).parent
            for source in package.rglob('*.py'):
                relative = source.relative_to(package)
                if '_resources' not in relative.parts:
                    sources['src/erstream/backends/dpa4c/' + relative.as_posix()] = hashlib.sha256(source.read_bytes()).hexdigest()
            sources['src/erstream/backends/dpa4c/compat/toolkit-producers.json'] = hashlib.sha256(REGISTRY.read_bytes()).hexdigest()
            semantic = dpa4c_bec_family_sha256(build)
            if build.get('architecture') != architecture:
                raise ValueError('native artifact architecture mismatch')
            streamed = any(build.get(name) for name in
                ('tile_local_charge_vjp', 'tile_local_energy_vjp', 'tile_moment_recompute'))
            recipe = dict(fitting='readonly', identity_order_elision=True,
                retire_reverse=True, retire_observable_cache=True,
                native_library_sha256=build['library_sha256'], node_tile=config.node_tile,
                fitting_subtile=config.fitting_subtile, native_tile_limit=config.node_tile,
                cell_list_max_nbins=config.cell_list_max_nbins, cell_bin_profile=config.cell_bin_profile,
                cell_counter_budget_bytes=config.cell_counter_budget_bytes, toolkit_ops=config.toolkit_ops,
                toolkit_source_identity=profile_identity(config.toolkit_ops),
                single_stream=True, final_accumulation='float64',
                folded_pair_tables=bool(build.get('folded_pair_tables')),
                recompute_state=bool(build.get('recompute_state')),
                semantic_abi_sha256=semantic)
            validate_tile_recipe(config, recipe, build)
            if config.node_tile == 65536 and not streamed:
                raise ValueError('64K requires the streamed schedule')
            schedule = 'streamed-heads-v1' if streamed else 'retained-heads-v1'
            recipe['execution_schedule'] = schedule
            arguments = dict(config=config, source_root=root, candidate=Path(entry.build), environment=environment,
                output=Path(output) / (build['library_sha256'] + '-' + schedule))
            if streamed:
                if (entry.readout_build is None or build.get('global_state_width') != 0
                        or any(build.get(name) is not True for name in
                            ('tile_local_energy_vjp', 'tile_local_charge_vjp',
                             'tile_local_virial', 'tile_moment_recompute'))):
                    raise ValueError('incomplete streamed producer/consumer ABI')
                _, readout_sources = _verify_artifact(root, entry.readout_build)
                sources.update(readout_sources)
                recipe.update(fft_plane_tile=8, readout_build_sha256=hashlib.sha256(
                    (Path(entry.readout_build) / 'build.json').read_bytes()).hexdigest())
                lowering = StreamedCudaInferenceLowering(evaluator,
                    readout_build=Path(entry.readout_build), **arguments)
            else:
                if entry.readout_build is not None:
                    raise ValueError('retained schedule does not consume a readout artifact')
                lowering = CudaInferenceLowering(evaluator, **arguments)
            identity = (lowering.identity, schedule)
            if identity in identities:
                raise ValueError('duplicate native library/schedule')
            identities.add(identity)
            strategies.append(NativeStrategy('native-' + lowering.identity[:16] + '-' + schedule,
                lowering, recipe, sources))
        except (ValueError, KeyError, TypeError, OSError) as exc:
            rejected.append(dict(build=str(entry.build), reason=str(exc)))
    return strategies, dict(rejected=rejected, generated=[dict(name=strategy.name,
        implementation=strategy.recipe) for strategy in strategies],
        scope='Source-verified structural candidates only; no measured costs, '
              'model/workload admission, capacity extrapolation or automatic enablement.')
