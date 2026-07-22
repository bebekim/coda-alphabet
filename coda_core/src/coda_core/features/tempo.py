"""Tempo feature: coda-duration classes from KDE minima + GMM cross-check.

Ported from sw-combinatoriality/code/2-tempo.ipynb, with two deliberate
improvements over the notebook:

- all analysis constants (clan, duration bounds, KDE bandwidth, grid,
  GMM components) come from config, not cell-literal magic numbers;
- the GMM is fed the same filtered durations as the KDE. The notebook's GMM
  cell referenced an undefined `omit_zeros` variable (kernel state from a
  deleted cell), making it non-reproducible.

The module also provides opt-in robustness sweeps (bandwidth -> extrema
counts, GMM component count -> BIC/AIC) for testing whether the paper's
"5 tempo classes" conclusion is stable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.signal import argrelextrema
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KernelDensity

from coda_core.models import CodaCorpus


def load_tempo_config(config_path: str | Path) -> dict[str, Any]:
    with open(config_path) as f:
        return yaml.safe_load(f)


def filter_durations(corpus: CodaCorpus, cfg: dict[str, Any]) -> np.ndarray:
    """Durations of the configured clan, anomalous annotations removed.

    Bounds are strict (d > min and d < max), matching the notebook.
    """
    bounds = cfg["duration_bounds"]
    durations = np.array(
        [c.duration for c in corpus.filter(clan=cfg["clan"]).codas]
    )
    mask = (durations > bounds["min"]) & (durations < bounds["max"])
    return durations[mask]


def _grid(cfg: dict[str, Any]) -> np.ndarray:
    g = cfg["kde"]["grid"]
    # arange(start, stop + step, step): includes `stop`, as in the notebook.
    return np.arange(g["start"], g["stop"] + g["step"], g["step"])


def kde_curve(
    durations: np.ndarray, cfg: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian KDE log-density evaluated on the configured grid.

    Returns (grid_points, log_density). Log-density, not probability —
    this is what the notebook plots and what argrelextrema operates on.
    """
    kde = KernelDensity(
        kernel=cfg["kde"]["kernel"], bandwidth=cfg["kde"]["bandwidth"]
    ).fit(np.asarray(durations, dtype=float).reshape(-1, 1))
    s = _grid(cfg)
    e = kde.score_samples(s.reshape(-1, 1))
    return s, e


def find_extrema(e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(minima_indices, maxima_indices) of the density curve.

    Minima are the valley bottoms between duration clusters — the tempo
    class cutoffs. Maxima are the cluster centers.
    """
    min_idx = argrelextrema(e, np.less)[0]
    max_idx = argrelextrema(e, np.greater)[0]
    return min_idx, max_idx


def classify(durations: np.ndarray, cutoffs: np.ndarray) -> np.ndarray:
    """Tempo class per duration: count of cutoffs at or below it (0..K)."""
    return np.digitize(np.asarray(durations, dtype=float), cutoffs)


def fit_gmm(durations: np.ndarray, gmm_cfg: dict[str, Any]) -> GaussianMixture:
    """Gaussian mixture cross-check on the same filtered durations."""
    return GaussianMixture(
        n_components=gmm_cfg["n_components"],
        random_state=gmm_cfg["random_state"],
    ).fit(np.asarray(durations, dtype=float).reshape(-1, 1))


def bandwidth_sweep(
    durations: np.ndarray, bandwidths: list[float], cfg: dict[str, Any]
) -> list[dict[str, Any]]:
    """Extrema counts per KDE bandwidth: is the cluster count stable?"""
    rows = []
    for bw in bandwidths:
        sweep_cfg = {**cfg, "kde": {**cfg["kde"], "bandwidth": bw}}
        s, e = kde_curve(durations, sweep_cfg)
        min_idx, max_idx = find_extrema(e)
        rows.append(
            {
                "bandwidth": bw,
                "n_minima": int(len(min_idx)),
                "n_maxima": int(len(max_idx)),
                "minima": [float(v) for v in s[min_idx]],
                "maxima": [float(v) for v in s[max_idx]],
            }
        )
    return rows


def gmm_model_selection(
    durations: np.ndarray, n_components_list: list[int], random_state: int
) -> list[dict[str, Any]]:
    """BIC/AIC per GMM component count: which cluster count wins?"""
    a = np.asarray(durations, dtype=float).reshape(-1, 1)
    rows = []
    for n in n_components_list:
        gm = GaussianMixture(n_components=n, random_state=random_state).fit(a)
        rows.append(
            {
                "n_components": n,
                "bic": float(gm.bic(a)),
                "aic": float(gm.aic(a)),
                "converged": bool(gm.converged_),
            }
        )
    return rows
