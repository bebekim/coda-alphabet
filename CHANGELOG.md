# Changelog

## Unreleased

- Relocated `project-ceti/coda-alphabet/` → `~/repositories/individual/coda-alphabet/`
  (original work, not an upstream clone). Source configs and legacy-pickle
  references now use `project-ceti/`-prefixed paths; all 58 tests and all
  three jobs verified from the new location.

## 0.1.0 — 2026-07-22

- Phase 0: project scaffold (hatchling build, uv workspace member, ruff/pytest config).
- Phase 1: foundations —
  - `coda_core.io`: typed loaders for `DominicaCodas.csv` and `sperm-whale-dialogues.csv`, legacy pickle readers
  - `coda_core.models`: `Coda`, `DialogueCoda`, `CodaCorpus`, `DialogueCorpus`
  - `coda_core.navigation`: `next_coda`, `previous_coda`, `interrupted`, `block_conversations`
  - `configs/sources/`: column contracts for both datasets
  - Tests for loaders and navigation (row counts, clan counts, navigation invariants)
- Phase 2 (rhythm):
  - `coda_core.features.rhythm`: normalized click positions, centroid computation,
    nearest-centroid assignment (overflow id 17), Ward dendrogram
  - `configs/features/rhythm.yml`: declared CodaType→rhythm map (shared-id
    representatives 4R2/5R2/8R reverse-engineered to match shipped mean_codas.p)
  - `jobs/run_rhythm.py`: artifacts + parity report
  - Parity: all 18 centroids match shipped artifact to float precision; assignment
    algorithm replays shipped rhythms.p at 100%; own-centroid assignment agrees at
    99.66% after id→index translation (shipped pickle stores list positions, not ids)
- Phase 2 (tempo):
  - `coda_core.features.tempo`: duration filtering (EC1, strict 0.1–1.75s),
    gaussian KDE on a 0.01s grid, argrelextrema minima→cutoffs, classification,
    GMM cross-check
  - GMM fix: the notebook's GMM cell referenced an undefined `omit_zeros`
    (deleted-cell kernel state); the module feeds the GMM the same filtered
    durations as the KDE
  - `configs/features/tempo.yml`: all magic constants declared; opt-in
    `robustness` section (bandwidth sweep + GMM BIC/AIC model selection)
  - `jobs/run_tempo.py`: cutoffs.json, tempo_assignments.csv, kde_curve.npz,
    gmm.json (+ robustness.json when enabled)
  - Parity: reproduces the paper cutoffs [0.45, 0.61, 0.93, 1.08] exactly
    (grid indices 35/51/83/98), 5 maxima, class sizes [2397, 624, 1618, 810,
    2288] on 7737 filtered EC1 codas
  - Robustness finding: the "5 tempo classes" conclusion is fragile — 5 maxima
    hold only for bandwidth 0.03–0.04 (9 maxima at bw=0.02, 3 at bw=0.06), and
    BIC model selection prefers 6 GMM components over 5
- Phase 2 (rubato):
  - `coda_core.features.rubato`: same-whale follow-up pairing (lookahead 4,
    <6s, <3 click diff, ornament-corrected durations), null-model buckets,
    drift + choral-overlap permutation tests (seeded; notebook was unseeded),
    coda triples + Spearman, overlapping-pair detection
  - `models.DialogueCoda.ornament_ici`: new field exposing column ICI_n — the
    gap to an ornament click. Proof from the notebook's correction code that
    nClicks does NOT count the ornament click
  - Boundary quirk ported: the notebook's getNextCoda checks the session root
    of the PREVIOUS candidate, so it can return a same-whale coda one row
    into the next session (17 of 2588 triples). Ported exactly as a private
    helper in rubato; coda_core.navigation.next_coda keeps the clean
    semantics (the notebook's getNext/getPrevious are not even inverse-
    consistent at boundaries)
  - Faithful asymmetries kept and documented: buckets hold raw durations but
    null bucket keys use ornament-corrected durations; ornaments compared
    `> 0` in pairing but `!= 1` in overlap
  - `configs/features/rubato.yml` + `jobs/run_rubato.py` (uses own
    dialogue_rhythms.npy when present, falls back to legacy rhythms.p)
  - Parity: 2647 pairs / 1193 ends, drift 0.0538s vs null 0.0781s
    (quantile 0.0001 @ 10k iters), 2588 triples Spearman 0.5674
    p=1.8e-220, 689 overlap pairs 0.0985s vs null 0.1189s (0.0001)
  - PRH accelerometer cells (28-30) quarantined: data not in repo
    ("available upon request")
