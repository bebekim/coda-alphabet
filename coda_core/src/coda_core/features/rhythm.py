"""Rhythm feature: normalized click-position patterns and rhythm types.

Ported from sw-combinatoriality/code/3-rhythm.ipynb, with two deliberate
improvements over the notebook:

- the CodaType -> rhythm map comes from config, not a hardcoded dict;
- centroid computation iterates the config map in declared order, making the
  representative type for shared rhythm ids deterministic (the notebook
  iterated an unordered set).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.cluster import hierarchy

from coda_core.models import CodaCorpus, DialogueCoda


def load_rhythm_config(config_path: str | Path) -> dict[str, Any]:
    with open(config_path) as f:
        return yaml.safe_load(f)


def relative_click_positions(icis: np.ndarray) -> np.ndarray:
    """Normalized cumulative click positions: [0, ..., 1].

    Click k's position is the sum of the first k ICIs divided by the total
    coda duration (sum of all ICIs). Zero-duration codas yield all zeros.
    """
    cum = np.concatenate([[0.0], np.cumsum(np.asarray(icis, dtype=float))])
    total = cum[-1]
    return cum / total if total > 0 else cum


def mean_patterns(
    corpus: CodaCorpus, cfg: dict[str, Any]
) -> dict[int, np.ndarray]:
    """Compute one mean normalized pattern per rhythm id.

    For each traditional coda type (in config-map order, skipping -1/NOISE),
    average the normalized patterns of that type's codas in the configured
    clan; the first type seen for a rhythm id provides its centroid.
    """
    clan = cfg["clan"]
    type_map: dict[str, int] = cfg["coda_type_map"]
    centroids: dict[int, np.ndarray] = {}
    for ctype, rid in type_map.items():
        if rid == -1 or rid in centroids:
            continue
        patterns: list[np.ndarray] = []
        for coda in corpus.filter(clan=clan).codas:
            if coda.coda_type != ctype:
                continue
            p = relative_click_positions(coda.icis)
            # Notebook guard: skip zero-duration codas and only average
            # same-length patterns (a coda type has a fixed click count).
            if p[-1] > 0 and (not patterns or len(patterns[-1]) == len(p)):
                patterns.append(p)
        if patterns:
            centroids[rid] = np.mean(np.array(patterns), axis=0)
    return centroids


def assign_rhythm(
    pattern: np.ndarray,
    centroids: dict[int, np.ndarray],
    overflow_rhythm_id: int,
) -> int:
    """Rhythm id of the nearest same-length centroid by MSE.

    Codas with no same-length centroid (e.g. more clicks than any
    traditional type) get `overflow_rhythm_id`. Reproduces the shipped
    rhythms.p assignment exactly.
    """
    candidates = [
        (float(np.mean((pattern - c) ** 2)), rid)
        for rid, c in centroids.items()
        if len(c) == len(pattern)
    ]
    if not candidates:
        return overflow_rhythm_id
    return min(candidates)[1]


def assign_dialogues(
    codas: list[DialogueCoda],
    centroids: dict[int, np.ndarray],
    overflow_rhythm_id: int,
) -> list[int]:
    """Assign a rhythm id to every dialogue coda, in order."""
    return [
        assign_rhythm(relative_click_positions(c.icis), centroids, overflow_rhythm_id)
        for c in codas
    ]


def pad_pattern(pattern: np.ndarray, length: int) -> np.ndarray:
    """Zero-pad a normalized pattern to `length` (for dendrogram linkage)."""
    out = np.zeros(length)
    out[: min(len(pattern), length)] = pattern[:length]
    return out


def ward_linkage(
    centroids: dict[int, np.ndarray], pad_length: int
) -> np.ndarray:
    """Ward-linkage matrix over zero-padded centroid patterns."""
    X = np.array([pad_pattern(c, pad_length) for _, c in sorted(centroids.items())])
    return hierarchy.linkage(X, method="ward")
