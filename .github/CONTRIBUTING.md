# Contributing

Use a focused branch and submit a pull request. State the concrete behavior changed, the affected adapter and hardware targets, and the checks performed.

Changes to charge projection, screening, electrostatics, derivative signs, tensor conventions or requested outputs require explicit reference comparisons. Report skipped GPU tests separately from passing tests.

Changes to generated code, compiler flags, precision or workspace ownership require new numerical validation. Benchmark complete workflows and report the hardware, software versions and timing method.

Keep unrelated training and application orchestration outside the inference engine. Do not add host paths, credentials, installed environments, model weights or unrestricted datasets. Preserve upstream copyright and licensing notices.

Upstream fixes should be submitted to the owning backend in small independent changes. Record the issue or pull request and remove the local compatibility patch once an upstream release contains it.

## Commits

One logical change per commit. The subject line is `type(scope): summary` in the imperative, lower case, at most
72 characters. Types: `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `build`, `ci`, `chore`. Scopes name the
package area, for example `compat`, `precision`, `tiles`, `prune`, `born`, `multigpu`, `pme`, `isolated`,
`calculators`, `md`, `presets`, `env`. The body states the behavior that changed and the checks performed, with
the hardware and software versions used for GPU validation.
