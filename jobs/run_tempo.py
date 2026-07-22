#!/usr/bin/env python
"""Run the tempo feature pipeline.

Usage (from coda-alphabet/):
    uv run python jobs/run_tempo.py

Outputs land in artifacts/tempo/:
    cutoffs.json              tempo class boundaries (KDE minima) + class sizes
    tempo_assignments.csv     coda_num, duration, tempo_class (filtered EC1)
    kde_curve.npz             evaluation grid + log-density curve
    gmm.json                  fitted GMM parameters (cross-check)
    robustness.json           only when robustness.enabled is true in config
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from coda_core.features import tempo
from coda_core.io import load_codas

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "coda_core" / "configs"


def main() -> int:
    cfg = tempo.load_tempo_config(CONFIGS / "features" / "tempo.yml")
    out_dir = ROOT / "artifacts" / "tempo"
    out_dir.mkdir(parents=True, exist_ok=True)

    codas = load_codas(CONFIGS / "sources" / "dswp_codas.yml")

    durations = tempo.filter_durations(codas, cfg)
    print(f"durations: {len(durations)} codas "
          f"(clan={cfg['clan']}, {cfg['duration_bounds']})")

    s, e = tempo.kde_curve(durations, cfg)
    min_idx, max_idx = tempo.find_extrema(e)
    cutoffs = s[min_idx]
    print(f"cutoffs (KDE minima): {[round(float(c), 2) for c in cutoffs]}")
    print(f"peaks (KDE maxima):   {[round(float(m), 2) for m in s[max_idx]]}")

    labels = tempo.classify(durations, cutoffs)
    class_sizes = np.bincount(labels).tolist()
    print(f"class sizes: {class_sizes}")

    gm = tempo.fit_gmm(durations, cfg["gmm"])
    gmm_means = sorted(float(m) for m in gm.means_.flatten())
    print(f"GMM means: {[round(m, 3) for m in gmm_means]} "
          f"(converged={gm.converged_})")

    np.savez(out_dir / "kde_curve.npz", grid=s, log_density=e)

    # Joinable assignments: coda_num keys back to DominicaCodas.csv rows.
    bounds = cfg["duration_bounds"]
    kept = [
        c for c in codas.filter(clan=cfg["clan"]).codas
        if bounds["min"] < c.duration < bounds["max"]
    ]
    pd.DataFrame(
        {
            "coda_num": [c.coda_num for c in kept],
            "duration": [c.duration for c in kept],
            "tempo_class": labels,
        }
    ).to_csv(out_dir / "tempo_assignments.csv", index=False)

    with open(out_dir / "cutoffs.json", "w") as f:
        json.dump(
            {
                "cutoffs": [float(c) for c in cutoffs],
                "peaks": [float(m) for m in s[max_idx]],
                "n_classes": int(len(cutoffs) + 1),
                "class_sizes": class_sizes,
                "n_codas": int(len(durations)),
                "bandwidth": cfg["kde"]["bandwidth"],
            },
            f,
            indent=2,
        )

    with open(out_dir / "gmm.json", "w") as f:
        json.dump(
            {
                "n_components": int(gm.n_components),
                "means": gmm_means,
                "variances": sorted(float(v) for v in gm.covariances_.flatten()),
                "weights": [float(w) for w in
                            sorted(gm.weights_[np.argsort(gm.means_.flatten())])],
                "converged": bool(gm.converged_),
                "bic": float(gm.bic(durations.reshape(-1, 1))),
            },
            f,
            indent=2,
        )

    if cfg.get("robustness", {}).get("enabled"):
        rob = cfg["robustness"]
        report = {
            "bandwidth_sweep": tempo.bandwidth_sweep(
                durations, rob["bandwidths"], cfg
            ),
            "gmm_model_selection": tempo.gmm_model_selection(
                durations, rob["gmm_components"], cfg["gmm"]["random_state"]
            ),
        }
        with open(out_dir / "robustness.json", "w") as f:
            json.dump(report, f, indent=2)
        best = min(report["gmm_model_selection"], key=lambda r: r["bic"])
        print(f"robustness: BIC best n_components={best['n_components']}; "
              f"extrema per bandwidth written to robustness.json")

    print(f"artifacts written to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
