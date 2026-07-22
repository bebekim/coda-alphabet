#!/usr/bin/env python
"""Run the rubato feature pipeline.

Usage (from coda-alphabet/):
    uv run python jobs/run_rubato.py

Rhythm assignments come from artifacts/rhythm/dialogue_rhythms.npy when
present (run jobs/run_rhythm.py first), else the shipped legacy rhythms.p.

Outputs land in artifacts/rubato/:
    rubato_report.json   pairing counts, drift + permutation results, triple
                         Spearman, choral-overlap + permutation results
    drift_pairs.csv      one row per matched same-whale pair
    overlap_pairs.csv    one row per overlapping (choral) pair
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from coda_core.features import rubato
from coda_core.io import load_dialogues, load_legacy_pickle

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "coda_core" / "configs"


def _load_rhythms() -> tuple[list[int], str]:
    own = ROOT / "artifacts" / "rhythm" / "dialogue_rhythms.npy"
    if own.exists():
        return np.load(own).tolist(), str(own.relative_to(ROOT))
    legacy = load_legacy_pickle("project-ceti/sw-combinatoriality/data/rhythms.p")
    return [int(r) for r in legacy], "project-ceti/sw-combinatoriality/data/rhythms.p (legacy)"


def main() -> int:
    cfg = rubato.load_rubato_config(CONFIGS / "features" / "rubato.yml")
    out_dir = ROOT / "artifacts" / "rubato"
    out_dir.mkdir(parents=True, exist_ok=True)

    dialogues = load_dialogues(CONFIGS / "sources" / "dswp_dialogues.yml")
    ornaments = [int(o) for o in
                 load_legacy_pickle("project-ceti/sw-combinatoriality/data/ornaments.p")]
    rhythms, rhythms_source = _load_rhythms()
    cutoffs = cfg["tempo_cutoffs"]
    n_iter = cfg["permutation"]["n_iter"]
    seed = cfg["permutation"]["random_state"]

    matched, n_ends = rubato.pair_consecutive(dialogues.codas, ornaments, cfg)
    print(f"pairs: {len(matched)} matched, {n_ends} ends "
          f"(rhythms from {rhythms_source})")

    buckets = rubato.build_buckets(dialogues.codas, rhythms, cutoffs)
    drift = rubato.drift_permutation_test(
        matched, buckets, rhythms, cutoffs, n_iter, seed
    )
    print(f"drift: observed={drift['observed']:.4f}s "
          f"null_mean={drift['null_mean']:.4f}s quantile={drift['quantile']:.4f}")

    val_x, val_y = rubato.coda_triples(
        dialogues.codas, cfg["triples"]["max_time_span_s"]
    )
    coef, p = spearmanr(val_x, val_y)
    print(f"triples: n={len(val_x)} spearman={coef:.4f} p={p:.2e}")

    overlaps = rubato.overlapping_pairs(
        dialogues.codas, ornaments, cfg["overlap"]["max_duration_diff_s"]
    )
    overlap = rubato.overlap_permutation_test(
        overlaps, buckets, rhythms, cutoffs, n_iter, seed
    )
    print(f"overlap: n={len(overlaps)} observed={overlap['observed']:.4f}s "
          f"null_mean={overlap['null_mean']:.4f}s quantile={overlap['quantile']:.4f}")

    pd.DataFrame(
        {
            "index": [pr.index for pr in matched],
            "curr_duration": [pr.curr_duration for pr in matched],
            "next_duration": [pr.next_duration for pr in matched],
            "curr_clicks": [pr.curr_clicks for pr in matched],
        }
    ).to_csv(out_dir / "drift_pairs.csv", index=False)
    pd.DataFrame(
        {
            "index": [pr.index for pr in overlaps],
            "prev_duration": [pr.prev_duration for pr in overlaps],
            "curr_duration": [pr.curr_duration for pr in overlaps],
        }
    ).to_csv(out_dir / "overlap_pairs.csv", index=False)

    report = {
        "rhythms_source": rhythms_source,
        "n_buckets": len(buckets),
        "pairing": {"matched": len(matched), "ends": n_ends},
        "drift": {k: v for k, v in drift.items() if k != "null_samples"},
        "triples": {
            "n": int(len(val_x)),
            "spearman": float(coef),
            "p_value": float(p),
        },
        "overlap": {
            "n_pairs": len(overlaps),
            **{k: v for k, v in overlap.items() if k != "null_samples"},
        },
        "permutation": {"n_iter": n_iter, "random_state": seed},
    }
    with open(out_dir / "rubato_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"artifacts written to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
