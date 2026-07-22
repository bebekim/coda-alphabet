"""Rhythm feature tests: unit behavior plus parity with shipped artifacts."""

from pathlib import Path

import numpy as np
import pytest

from coda_core.features import rhythm
from coda_core.io import load_legacy_pickle

ROOT = Path(__file__).resolve().parents[1]
RHYTHM_CFG = ROOT / "coda_core" / "configs" / "features" / "rhythm.yml"


@pytest.fixture(scope="module")
def cfg():
    return rhythm.load_rhythm_config(RHYTHM_CFG)


@pytest.fixture(scope="module")
def centroids(codas, cfg):
    return rhythm.mean_patterns(codas, cfg)


class TestRelativeClickPositions:
    def test_known_pattern(self):
        # ICIs [1, 1, 2] -> click times [0, 1, 2, 4] -> [0, .25, .5, 1]
        p = rhythm.relative_click_positions(np.array([1.0, 1.0, 2.0]))
        assert np.allclose(p, [0.0, 0.25, 0.5, 1.0])

    def test_zero_duration(self):
        assert np.allclose(rhythm.relative_click_positions(np.zeros(3)), 0.0)


class TestMeanPatterns:
    def test_all_18_rhythm_ids(self, centroids):
        assert sorted(centroids) == list(range(18))

    def test_patterns_normalized(self, centroids):
        for c in centroids.values():
            assert c[0] == 0.0
            assert abs(c[-1] - 1.0) < 1e-9

    def test_parity_with_shipped_mean_codas(self, centroids):
        """All 18 regenerated centroids match the shipped artifact to float
        precision (config declares the reverse-engineered representative
        types for shared ids: 4R2/5R2/8R)."""
        shipped = load_legacy_pickle("project-ceti/sw-combinatoriality/data/mean_codas.p")
        for rid, pat in centroids.items():
            best = min(
                float(np.mean((pat - s) ** 2)) for s in shipped if len(s) == len(pat)
            )
            assert best < 1e-6, f"rhythm {rid}: best shipped MSE {best}"


class TestAssignment:
    def test_replay_with_shipped_centroids_is_exact(self, dialogues, cfg):
        """The assignment algorithm, given the original centroids, must
        reproduce the shipped rhythms.p for every one of the 3840 codas."""
        shipped_mc = load_legacy_pickle("project-ceti/sw-combinatoriality/data/mean_codas.p")
        shipped_r = load_legacy_pickle("project-ceti/sw-combinatoriality/data/rhythms.p")
        centroids = {i: np.asarray(s) for i, s in enumerate(shipped_mc)}
        replay = rhythm.assign_dialogues(
            dialogues.codas, centroids, cfg["assignment"]["overflow_rhythm_id"]
        )
        assert replay == list(shipped_r)

    def test_own_centroids_high_agreement(self, dialogues, cfg, centroids):
        """Own-centroid assignments must match shipped rhythms.p after
        translating rhythm ids to shipped list indices (the shipped artifact
        stores positions in its arbitrarily-ordered mean_codas list, not
        canonical rhythm ids)."""
        shipped_mc = load_legacy_pickle("project-ceti/sw-combinatoriality/data/mean_codas.p")
        shipped_r = np.array(load_legacy_pickle("project-ceti/sw-combinatoriality/data/rhythms.p"))
        overflow = cfg["assignment"]["overflow_rhythm_id"]

        id2idx = {}
        for rid, pat in centroids.items():
            id2idx[rid] = min(
                ((float(np.mean((pat - s) ** 2)), j) for j, s in enumerate(shipped_mc)
                 if len(s) == len(pat))
            )[1]
        id2idx[overflow] = overflow  # shipped used literal 17 for overflow rows

        own = np.array(
            rhythm.assign_dialogues(dialogues.codas, centroids, overflow)
        )
        translated = np.array([id2idx[v] for v in own])
        agreement = float(np.mean(translated == shipped_r))
        assert agreement > 0.99


class TestDendrogram:
    def test_linkage_shape(self, cfg, centroids):
        Z = rhythm.ward_linkage(centroids, cfg["dendrogram"]["pad_length"])
        assert Z.shape == (len(centroids) - 1, 4)
