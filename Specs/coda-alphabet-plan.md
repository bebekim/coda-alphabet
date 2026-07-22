# Spec: coda-alphabet — config-driven rewrite of sw-combinatoriality + compression-lineage lab

Status: draft for review
Date: 2026-07-22

## 1. Goal

Two coupled goals:

1. **Rewrite** the `sw-combinatoriality` notebook pipeline (rhythm / tempo / rubato /
   ornamentation / information capacity) as a config-driven Python package with
   separated business logic, following the `nectr_data_eng` / `khc` conventions
   (core package + YAML configs + thin job entrypoints + tests).
2. **Build a compression-lineage lab** on top: treat coda sequences as symbol
   strings, estimate cross-entropy via compression (`C(A+B) - C(A)`), compute NCD
   matrices, and build phylogenetic trees of whales / units / clans — with
   pluggable coda encodings so the current 18-rhythm categorisation can be
   challenged by experiment.

Non-goal: re-deriving annotations from raw audio (that is the MATLAB PAM
pipeline's job; we consume its outputs as CSV).

## 2. Source material (what we learned from the notebooks)

All 7 notebooks in `sw-combinatoriality/code/` are Python:

| Notebook | Function | Key facts |
|---|---|---|
| 1-exchange-plot | Renders "Book of Whales" conversation timelines | grouping params: `max_diff=15s`, `max_click_diff=2` |
| 2-tempo | 5 tempo classes from coda Duration | EC1-only, outliers 0.1–1.75 s dropped, KDE bw=0.035, minima as cut points, GMM(5) validation; **broken cell** (`omit_zeros` undefined) |
| 3-rhythm | 18 rhythm types | **hardcoded** CodaType→rhythm dict (no clustering!); normalized cumulative ICI patterns; Ward dendrogram of the 18 averages |
| 4-rubato | Tempo drift within/between whales | dialogues CSV + `ornaments.p` + `rhythms.p`; 10k-iter permutation tests, **unseeded**; final cells need missing `data/PRH_all/` DTAG files |
| 5-ornament | Extra-click analysis | MSE-vs-cluster permutation test, KS test on last-ICI ratio, Fisher exact on conversation position & chorusing |
| 6-information-capacity | Bits/coda arithmetic | 18×5×3×2 = 540 symbols; no data |
| 7-supplementary | Descriptives | click-count hist, response times, duration-sorted codas |

Cross-cutting findings the rewrite must address:

- **Duplicated helpers**: `return_relative`, `getNextCoda`, `getPreviousCoda`,
  `interrupted`, `compute_quantile`, CSV loading — copy-pasted per notebook.
- **Magic constants are the science**: tempo cutoffs 0.45/0.61/0.93/1.08 s,
  time windows 6/8/12/15/30 s, KDE bw 0.035, GMM n=5, conversation gaps →
  all become config values.
- **Provenance gap**: `rhythms.p`, `ornaments.p`, `tempos-dict.p`,
  `mean_codas.p` ship as precomputed pickles with no generating code.
  The rewrite must regenerate them from CSV and verify against shipped artifacts.
- **Reproducibility**: all permutation tests unseeded → seed in config.
- **Broken/missing parts**: `omit_zeros` bug; missing PRH accelerometer data
  ("available upon request") → quarantined, not ported.

## 3. Target structure

New sibling project in the workspace; `sw-combinatoriality` stays a pristine
upstream reference. Standalone uv project at `~/repositories/individual/coda-alphabet`
(moved out of `project-ceti/` on 2026-07-22: original work, not an upstream
clone; data referenced via `project-ceti/`-prefixed paths).

```
coda-alphabet/
├── pyproject.toml                  # uv/hatchling; deps: numpy pandas scipy
│                                   #   scikit-learn matplotlib seaborn pyyaml pytest
├── README.md
├── CHANGELOG.md
├── coda_core/
│   ├── src/coda_core/
│   │   ├── io/                     # CSV loaders (typed schemas), legacy pickle readers
│   │   ├── models/                 # Coda, Dialogue, Conversation dataclasses
│   │   ├── navigation/             # next/previous/interrupted, conversation blocking
│   │   ├── features/               # rhythm.py tempo.py rubato.py ornament.py
│   │   ├── metrics/                # information_capacity.py, permutation.py (seeded)
│   │   ├── serialize/              # coda -> symbol string (pluggable encoders)
│   │   ├── compression/            # gzip/zstd wrappers, cross-entropy, NCD
│   │   ├── lineage/                # distance matrix -> NJ/UPGMA tree
│   │   └── visualize/              # paper figures as functions
│   └── configs/
│       ├── sources/dswp_codas.yml      # paths + column contracts
│       ├── sources/dswp_dialogues.yml
│       ├── features/rhythm.yml         # CodaType->rhythm map (declared, swappable)
│       ├── features/tempo.yml          # bw, cutoffs, gmm components, outlier range
│       ├── features/rubato.yml         # time windows, n_permutations, seed
│       ├── features/ornament.yml
│       └── jobs/
│           ├── alphabet.yml            # full feature pipeline
│           └── lineage_sweep.yml       # pairs x encodings x compressors
├── jobs/                         # thin entrypoints, e.g.
│   ├── run_alphabet.py           #   uv run python jobs/run_alphabet.py --config ...
│   └── run_lineage.py
├── artifacts/                    # run outputs, gitignored, keyed by config hash
└── tests/
```

## 4. Phases

**Phase 0 — Scaffold** (this spec, then skeleton)
- Project skeleton, pyproject, ruff, pytest, empty packages, README/CHANGELOG.

**Phase 1 — Foundations**
- `io` loaders for `DominicaCodas.csv` (8,718 codas, 37 whales, 2 clans) and
  `sperm-whale-dialogues.csv` (3,839 exchanges); `models`; `navigation`.
- Tests: loader row counts, column contracts, navigation invariants vs. known cases.

**Phase 2 — Feature pipelines** (each: module + config + job + parity test)
1. `rhythm` — normalized ICI patterns; declared CodaType→rhythm map; regenerate
   `rhythms.p` + `mean_codas.p`; parity: 18 average patterns match notebook fig 1 data.
2. `tempo` — KDE + minima cutoffs + GMM; fix `omit_zeros`; parity: 5 cutoff values
   match notebook (0.45/0.61/0.93/1.08).
3. `rubato` + `ornament` — seeded permutation tests; regenerate `ornaments.p`;
   parity: p-value conclusions match paper direction (exact values will differ
   slightly from unseeded originals — documented).
4. `metrics/information_capacity` — trivial module.

**Phase 3 — Compression-lineage lab**
- `serialize`: encoders = {rhythm18, traditional35, ici_quantized(bins configurable)};
  config-selected.
- `compression`: gzip + zstd (lzma) backends; cross-entropy estimate
  `H(B|A) ≈ C(A+B) − C(A)`; NCD.
- `lineage`: distance matrix → tree (scipy hierarchical / Bio.Phylo if needed).
- `configs/jobs/lineage_sweep.yml`: whale-pair sweep (37×37 ordered pairs),
  encodings × compressors as grid; artifacts keyed by config hash.
- Validation milestone: 5-whale pilot; inspect tree vs known social units;
  then full sweep; then unit/clan-level aggregation.

**Phase 4 — Hardening & docs**
- Parity test suite vs notebook outputs; README with reproduction commands;
  CHANGELOG; (optional) thin notebook that calls jobs for presentation.

## 5. Verification strategy

- Every ported figure/statistic gets a test comparing against either (a) the
  executed notebook outputs we already generated (`3-rhythm-executed.ipynb`,
  figures), or (b) the shipped pickles.
- Permutation tests run with fixed seeds; report value + CI.
- Compression sweeps must be byte-deterministic given config (compressor level
  pinned in config).

## 6. Risks / open questions

1. `rhythms.p` / `ornaments.p` regeneration may not exactly match shipped
   pickles (upstream generating code absent) — accept divergence if statistics
   reproduce; document deltas.
2. Short-sequence compression noise → multi-compressor robustness built in from
   the start; tree stability reported across backends.
3. Data scope: 2 clans only (EC1 7,770 / EC2 949). Whale/unit-level lineage is
   meaningful now; global clan genealogy needs external corpora (later).
4. PRH behavior data unavailable → rubato-behavior cells not ported.
5. Open: does the user want `jobs/` as plain scripts or a `coda` CLI
   (console_scripts entry point)? Default: plain scripts first.
