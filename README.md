# coda-alphabet

Config-driven rewrite of the [Project CETI `sw-combinatoriality`](https://github.com/Project-CETI/sw-combinatoriality)
notebook pipeline (rhythm / tempo / rubato / ornamentation / information capacity),
plus a compression-lineage lab for sperm whale coda sequences.

Design spec: [`../project-ceti/Specs/coda-alphabet-plan.md`](../project-ceti/Specs/coda-alphabet-plan.md).

Lives as a sibling of `project-ceti/` (which holds the upstream Project-CETI
clones); source configs reference the clone data via `project-ceti/`-prefixed
paths.

## Layout

- `coda_core/src/coda_core/` — business logic (io, models, navigation, features, metrics, serialize, compression, lineage, visualize)
- `coda_core/configs/` — YAML configs: data sources, feature parameters, job definitions
- `jobs/` — thin entrypoints wiring configs to core logic
- `tests/` — pytest suite, including parity tests against the original notebook outputs
- `artifacts/` — run outputs keyed by config hash (gitignored)

## Conventions

- All scientific parameters live in YAML configs, never hardcoded in `coda_core`.
- All randomness (permutation tests, sweeps) is seeded from config.
- Run everything through `uv run` from the workspace root or this directory.
