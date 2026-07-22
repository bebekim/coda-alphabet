#!/usr/bin/env python
"""Run the rhythm feature pipeline.

Usage (from coda-alphabet/):
    uv run python jobs/run_rhythm.py

Outputs land in artifacts/rhythm/:
    mean_patterns.pickle      dict[rhythm_id -> normalized centroid pattern]
    dialogue_rhythms.npy      per-dialogue-coda rhythm assignment (3840,)
    linkage.npy               Ward linkage matrix over padded centroids
    parity_report.json        comparison vs the shipped legacy pickles
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np

from coda_core.features import rhythm
from coda_core.io import load_codas, load_dialogues, load_legacy_pickle

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "coda_core" / "configs"


def main() -> int:
    cfg = rhythm.load_rhythm_config(CONFIGS / "features" / "rhythm.yml")
    out_dir = ROOT / "artifacts" / "rhythm"
    out_dir.mkdir(parents=True, exist_ok=True)

    codas = load_codas(CONFIGS / "sources" / "dswp_codas.yml")
    dialogues = load_dialogues(CONFIGS / "sources" / "dswp_dialogues.yml")

    centroids = rhythm.mean_patterns(codas, cfg)
    print(f"centroids: {len(centroids)} rhythm types, "
          f"click counts {sorted(len(c) for c in centroids.values())}")

    overflow = cfg["assignment"]["overflow_rhythm_id"]
    assignment = rhythm.assign_dialogues(dialogues.codas, centroids, overflow)
    counts = np.bincount(assignment, minlength=18)
    print(f"assignment distribution: {counts.tolist()}")

    Z = rhythm.ward_linkage(centroids, cfg["dendrogram"]["pad_length"])

    with open(out_dir / "mean_patterns.pickle", "wb") as f:
        pickle.dump(centroids, f)
    np.save(out_dir / "dialogue_rhythms.npy", np.array(assignment))
    np.save(out_dir / "linkage.npy", Z)

    # Parity vs shipped legacy artifacts (best-effort; skipped if absent).
    report: dict = {}
    try:
        shipped_mc = load_legacy_pickle("project-ceti/sw-combinatoriality/data/mean_codas.p")
        shipped_r = load_legacy_pickle("project-ceti/sw-combinatoriality/data/rhythms.p")

        centroid_mse = {}
        for rid, pat in centroids.items():
            best = min(
                (float(np.mean((pat - s) ** 2)), j)
                for j, s in enumerate(shipped_mc) if len(s) == len(pat)
            )
            centroid_mse[str(rid)] = {"mse": best[0], "shipped_index": best[1]}
        report["centroid_parity"] = centroid_mse

        shipped_centroids = {i: np.asarray(s) for i, s in enumerate(shipped_mc)}
        replay = rhythm.assign_dialogues(dialogues.codas, shipped_centroids, overflow)
        report["assignment_replay_agreement"] = float(
            np.mean(np.array(replay) == np.array(shipped_r))
        )
        # Shipped rhythms.p stores positions in its arbitrarily-ordered
        # mean_codas list; translate our canonical ids before comparing.
        id2idx = {int(rid): v["shipped_index"] for rid, v in centroid_mse.items()}
        id2idx[overflow] = overflow
        translated = np.array([id2idx[int(v)] for v in assignment])
        report["own_centroids_agreement_translated"] = float(
            np.mean(translated == np.array(shipped_r))
        )
        print(f"parity: replay={report['assignment_replay_agreement']:.4f} "
              f"own-centroids(translated)={report['own_centroids_agreement_translated']:.4f}")
    except FileNotFoundError as e:
        report["parity_skipped"] = str(e)

    with open(out_dir / "parity_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"artifacts written to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
