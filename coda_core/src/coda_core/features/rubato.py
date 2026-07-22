"""Rubato feature: tempo drift, triple consistency, and choral matching.

Ported from sw-combinatoriality/code/4-rubato.ipynb, with these deliberate
improvements over the notebook:

- permutation nulls are seeded (the notebook called random.randint unseeded,
  so its p-values varied run to run);
- all gates (lookahead, time gaps, click difference, duration-difference
  filter, tempo cutoffs) come from config;
- null draws are vectorized by bucket group (identical distribution, much
  faster than the notebook's per-pair Python loop).

Faithful-port notes (behavior preserved on purpose):

- pairing uses the notebook's hardcoded row guard: the LAST data row can
  never be a follow-up partner (notebook: `i + j < 3840`);
- the null model buckets hold RAW durations, but each pair's bucket key is
  computed from the ORNAMENT-CORRECTED current duration — an asymmetry in the
  original code, kept for parity;
- ornaments are compared with `> 0` in pairing but `!= 1` in overlap
  detection, exactly as the notebook does.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from coda_core.models import DialogueCoda
from coda_core.navigation import interrupted


def _get_next_coda(codas: list[DialogueCoda], i: int) -> int:
    """Exact port of the notebook's getNextCoda, INCLUDING its boundary lag.

    The notebook's loop checks the session root of the PREVIOUS candidate,
    not the current one, so after processing the last row of a session it
    whale-checks (and can return) the first row of the NEXT session. The
    clean coda_core.navigation.next_coda stops at the boundary instead,
    which costs 17 of the notebook's 2588 triples. Kept local to this
    module: navigation stays a sane reusable API.
    """
    n = len(codas)
    if i < 0 or i >= n:
        return -1
    whale = codas[i].whale
    start_root = codas[i].file_root
    book_next = codas[min(n - 1, i + 1)].file_root
    found = -1
    while found == -1 and i < n - 1 and start_root == book_next:
        i += 1
        book_next = codas[i].file_root
        if codas[i].whale == whale:
            found = i
    return found


@dataclass(frozen=True)
class DriftPair:
    """A coda and its follow-up by the same whale (ornament-corrected)."""

    curr_duration: float
    next_duration: float
    curr_clicks: int
    index: int  # data-row index of the current coda


@dataclass(frozen=True)
class OverlapPair:
    """Adjacent rows where the second coda starts during the first."""

    prev_duration: float
    curr_duration: float
    index: int  # data-row index of the second (interrupting) coda


def load_rubato_config(config_path: str | Path) -> dict[str, Any]:
    with open(config_path) as f:
        return yaml.safe_load(f)


def tempo_class(duration: float, cutoffs: list[float]) -> int:
    """Tempo class index: count of cutoffs at or below the duration."""
    return int(np.digitize(duration, cutoffs))


def pair_consecutive(
    codas: list[DialogueCoda], ornaments: list[int], cfg: dict[str, Any]
) -> tuple[list[DriftPair], int]:
    """Pair each coda with its same-whale follow-up (notebook cell 5).

    Scans up to max_lookahead rows ahead; the first row by the same whale in
    the same session, starting within max_time_gap_s and with click-count
    difference strictly below max_click_diff, becomes the follow-up.
    Ornamented durations are de-ornamented (ornament_ici subtracted). Rows
    with no follow-up are counted as 'ends'. Returns (matched, n_ends).
    """
    p = cfg["pairing"]
    matched: list[DriftPair] = []
    n_ends = 0
    n = len(codas)
    for d in range(n):
        curr = codas[d]
        found = False
        for j in range(1, p["max_lookahead"] + 1):
            partner = d + j
            if partner >= n - 1:  # faithful: notebook's `i + j < 3840` guard
                break
            nxt = codas[partner]
            if (
                nxt.file_root == curr.file_root
                and nxt.whale == curr.whale
                and nxt.ts_to - curr.ts_to < p["max_time_gap_s"]
                and abs(curr.n_clicks - nxt.n_clicks) < p["max_click_diff"]
            ):
                found = True
                curr_dur = curr.duration
                next_dur = nxt.duration
                if ornaments[d] > 0:
                    curr_dur -= curr.ornament_ici
                if ornaments[partner] > 0:
                    next_dur -= nxt.ornament_ici
                if curr_dur >= 0:  # notebook prints + skips negative corrections
                    matched.append(
                        DriftPair(curr_dur, next_dur, curr.n_clicks, d)
                    )
                break
        if not found:
            n_ends += 1
    return matched, n_ends


def build_buckets(
    codas: list[DialogueCoda], rhythms: list[int], cutoffs: list[float]
) -> dict[str, list[float]]:
    """Null-model buckets: "rhythmId-tempoClass" -> raw durations (cell 8)."""
    buckets: dict[str, list[float]] = {}
    for d, coda in enumerate(codas):
        key = f"{rhythms[d]}-{tempo_class(coda.duration, cutoffs)}"
        buckets.setdefault(key, []).append(coda.duration)
    return buckets


def drift_statistic(pairs: list[DriftPair]) -> float:
    """Mean |current - follow-up| duration across matched pairs (cell 6)."""
    return float(np.mean([abs(p.curr_duration - p.next_duration) for p in pairs]))


def overlap_statistic(pairs: list[OverlapPair]) -> float:
    """Mean |prev - curr| duration across overlapping pairs (cell 17)."""
    return float(np.mean([abs(p.prev_duration - p.curr_duration) for p in pairs]))


def permutation_quantile(value: float, null_samples: list[float]) -> float:
    """Exact port of the notebook's compute_quantile: (position + 1) / n,
    where position is the rank of `value` among the sorted nulls (n if the
    value exceeds every null, giving a quantile > 1)."""
    sorted_nulls = sorted(null_samples)
    position = len(sorted_nulls)
    for i, s in enumerate(sorted_nulls):
        if s >= value:
            position = i
            break
    return (position + 1) / len(sorted_nulls)


def _group_by_bucket(
    indices: list[int],
    key_durations: list[float],
    rhythms: list[int],
    cutoffs: list[float],
) -> dict[str, np.ndarray]:
    groups: dict[str, list[int]] = {}
    for pos, (d, dur) in enumerate(zip(indices, key_durations)):
        key = f"{rhythms[d]}-{tempo_class(dur, cutoffs)}"
        groups.setdefault(key, []).append(pos)
    return {k: np.array(v) for k, v in groups.items()}


def _permutation_nulls(
    base: np.ndarray,
    groups: dict[str, np.ndarray],
    buckets: dict[str, list[float]],
    n_iter: int,
    rng: np.random.Generator,
) -> list[float]:
    """Null distribution of mean |base - random same-bucket duration|.

    Vectorized per bucket group; draws are iid uniform within the bucket,
    identical in distribution to the notebook's per-pair random.randint.
    """
    bucket_arrays = {k: np.asarray(v) for k, v in buckets.items()}
    nulls = []
    for _ in range(n_iter):
        diffs = np.empty(len(base))
        for key, positions in groups.items():
            b = bucket_arrays[key]
            draws = b[rng.integers(0, len(b), size=len(positions))]
            diffs[positions] = np.abs(base[positions] - draws)
        nulls.append(float(diffs.mean()))
    return nulls


def drift_permutation_test(
    pairs: list[DriftPair],
    buckets: dict[str, list[float]],
    rhythms: list[int],
    cutoffs: list[float],
    n_iter: int,
    random_state: int,
) -> dict[str, Any]:
    """Cells 9-12: is real drift smaller than same-bucket random drift?

    Bucket keys use the ORNAMENT-CORRECTED current duration (faithful to the
    notebook, whose buckets themselves hold raw durations).
    """
    rng = np.random.default_rng(random_state)
    observed = drift_statistic(pairs)
    groups = _group_by_bucket(
        [p.index for p in pairs],
        [p.curr_duration for p in pairs],
        rhythms,
        cutoffs,
    )
    base = np.array([p.curr_duration for p in pairs])
    nulls = _permutation_nulls(base, groups, buckets, n_iter, rng)
    return {
        "observed": observed,
        "null_mean": float(np.mean(nulls)),
        "quantile": permutation_quantile(observed, nulls),
        "n_iter": n_iter,
        "null_samples": nulls,
    }


def coda_triples(
    codas: list[DialogueCoda], max_time_span_s: float
) -> tuple[np.ndarray, np.ndarray]:
    """Same-whale coda triples within a time span (cell 14).

    Returns (drift_to_third, drift_to_second): durations are raw
    (no ornament correction in the notebook here).
    """
    val_x, val_y = [], []
    for i in range(len(codas)):
        nid = _get_next_coda(codas, i)
        if nid == -1:
            continue
        lid = _get_next_coda(codas, nid)
        if lid == -1:
            continue
        if codas[lid].ts_to - codas[i].ts_to < max_time_span_s:
            val_x.append(codas[lid].duration - codas[i].duration)
            val_y.append(codas[nid].duration - codas[i].duration)
    return np.array(val_x), np.array(val_y)


def overlapping_pairs(
    codas: list[DialogueCoda], ornaments: list[int], max_duration_diff_s: float
) -> list[OverlapPair]:
    """Adjacent overlapping rows with similar durations (cell 17).

    A pair is kept when coda i starts while coda i-1 still sounds, neither is
    ornament-flagged (!= 1, as in the notebook), both share a session, and
    |duration difference| < max_duration_diff_s.
    """
    pairs = []
    for i in range(len(codas)):
        if ornaments[i] == 1:
            continue
        if interrupted(codas, i - 1) != i:
            continue
        if ornaments[i - 1] == 1:
            continue
        if codas[i].file_root != codas[i - 1].file_root:
            continue
        prev_dur = codas[i - 1].duration
        curr_dur = codas[i].duration
        if abs(curr_dur - prev_dur) < max_duration_diff_s:
            pairs.append(OverlapPair(prev_dur, curr_dur, i))
    return pairs


def overlap_permutation_test(
    pairs: list[OverlapPair],
    buckets: dict[str, list[float]],
    rhythms: list[int],
    cutoffs: list[float],
    n_iter: int,
    random_state: int,
) -> dict[str, Any]:
    """Cells 19-21: is choral duration matching tighter than chance?

    Faithful asymmetry: the null keeps the FIRST duration and redraws the
    SECOND from a bucket keyed by the second coda's rhythm and tempo class.
    """
    rng = np.random.default_rng(random_state)
    observed = overlap_statistic(pairs)
    groups = _group_by_bucket(
        [p.index for p in pairs],
        [p.curr_duration for p in pairs],
        rhythms,
        cutoffs,
    )
    base = np.array([p.prev_duration for p in pairs])
    nulls = _permutation_nulls(base, groups, buckets, n_iter, rng)
    return {
        "observed": observed,
        "null_mean": float(np.mean(nulls)),
        "quantile": permutation_quantile(observed, nulls),
        "n_iter": n_iter,
        "null_samples": nulls,
    }
