"""Tempo feature tests.

Characterization tests for the faithful port of 2-tempo.ipynb: expected
values below were produced by running the notebook's exact algorithm
(genfromtxt column 3, EC1 filter, 0.1 < d < 1.75, gaussian KDE bw=0.035,
0.01s grid, argrelextrema minima, 5-component GMM with random_state=0).
"""

from pathlib import Path

import numpy as np
import pytest

from coda_core.features import tempo
from coda_core.models import Coda, CodaCorpus

ROOT = Path(__file__).resolve().parents[1]
TEMPO_CFG = ROOT / "coda_core" / "configs" / "features" / "tempo.yml"

# Ground truth from 2-tempo.ipynb's algorithm on DominicaCodas.csv.
EC1_COUNT = 7770
FILTERED_COUNT = 7737
MINIMA_GRID_IDX = [35, 51, 83, 98]
PAPER_CUTOFFS = [0.45, 0.61, 0.93, 1.08]
N_MAXIMA = 5
CLASS_SIZES = [2397, 624, 1618, 810, 2288]
GMM_MEANS = [0.3289, 0.5151, 0.7904, 1.0753, 1.2905]


@pytest.fixture(scope="module")
def cfg():
    return tempo.load_tempo_config(TEMPO_CFG)


@pytest.fixture(scope="module")
def filtered(codas, cfg):
    return tempo.filter_durations(codas, cfg)


@pytest.fixture(scope="module")
def curve(filtered, cfg):
    return tempo.kde_curve(filtered, cfg)


def _corpus(rows):
    """Build a minimal CodaCorpus from (duration, clan) pairs."""
    return CodaCorpus(
        [
            Coda(
                coda_num=str(i),
                date="",
                n_clicks=2,
                duration=d,
                icis=np.array([d]),
                coda_type="",
                clan=clan,
                unit="",
                unit_num="",
                whale_id="",
            )
            for i, (d, clan) in enumerate(rows)
        ]
    )


class TestFilterDurations:
    def test_synthetic_strict_bounds_and_clan(self):
        corpus = _corpus(
            [
                (0.5, "EC1"),   # kept
                (0.1, "EC1"),   # boundary: strict >, dropped
                (1.75, "EC1"),  # boundary: strict <, dropped
                (0.05, "EC1"),  # too short
                (2.0, "EC1"),   # too long
                (0.5, "EC2"),   # wrong clan
            ]
        )
        cfg = {
            "clan": "EC1",
            "duration_bounds": {"min": 0.1, "max": 1.75},
        }
        out = tempo.filter_durations(corpus, cfg)
        assert out.tolist() == [0.5]

    def test_real_data_counts(self, codas, cfg):
        ec1 = codas.filter(clan="EC1")
        assert len(ec1) == EC1_COUNT

    def test_real_data_filtered_count(self, filtered):
        assert len(filtered) == FILTERED_COUNT


class TestKdeCurve:
    def test_grid_shape(self, filtered, cfg):
        s, e = tempo.kde_curve(filtered, cfg)
        # arange(0.1, 1.75 + 0.01, 0.01) -> 166 evaluation points
        assert s.shape == e.shape == (166,)
        assert s[0] == pytest.approx(0.1)
        assert s[-1] == pytest.approx(1.75)

    def test_minima_match_notebook(self, filtered, cfg):
        s, e = tempo.kde_curve(filtered, cfg)
        min_idx, max_idx = tempo.find_extrema(e)
        assert min_idx.tolist() == MINIMA_GRID_IDX
        assert np.allclose(s[min_idx], PAPER_CUTOFFS)

    def test_five_maxima(self, filtered, cfg):
        _, e = tempo.kde_curve(filtered, cfg)
        _, max_idx = tempo.find_extrema(e)
        assert len(max_idx) == N_MAXIMA


class TestClassify:
    def test_synthetic(self):
        cutoffs = np.array([0.45, 0.61, 0.93, 1.08])
        labels = tempo.classify(np.array([0.2, 0.5, 0.7, 1.0, 1.5]), cutoffs)
        assert labels.tolist() == [0, 1, 2, 3, 4]

    def test_real_data_class_sizes(self, filtered, cfg):
        s, e = tempo.kde_curve(filtered, cfg)
        min_idx, _ = tempo.find_extrema(e)
        labels = tempo.classify(filtered, s[min_idx])
        assert np.bincount(labels).tolist() == CLASS_SIZES


class TestGmm:
    def test_five_components_converge(self, filtered, cfg):
        gm = tempo.fit_gmm(filtered, cfg["gmm"])
        assert gm.converged_
        assert gm.n_components == 5

    def test_means_align_with_kde_peaks(self, filtered, cfg):
        """The fixed GMM (fed the same filtered durations as the KDE, not the
        notebook's undefined `omit_zeros`) finds the same 5 clusters."""
        gm = tempo.fit_gmm(filtered, cfg["gmm"])
        means = sorted(gm.means_.flatten().tolist())
        assert means == pytest.approx(GMM_MEANS, abs=5e-3)


@pytest.fixture(scope="module")
def bimodal():
    rng = np.random.default_rng(0)
    return np.concatenate(
        [rng.normal(0.4, 0.03, 300), rng.normal(1.2, 0.03, 300)]
    )


class TestRobustnessSweeps:
    def test_bandwidth_sweep_structure(self, bimodal, cfg):
        rows = tempo.bandwidth_sweep(bimodal, [0.02, 0.05], cfg)
        assert len(rows) == 2
        for row, bw in zip(rows, [0.02, 0.05]):
            assert row["bandwidth"] == bw
            assert isinstance(row["n_minima"], int)
            assert isinstance(row["n_maxima"], int)

    def test_bandwidth_sweep_recovers_two_modes(self, bimodal, cfg):
        rows = tempo.bandwidth_sweep(bimodal, [0.05], cfg)
        assert rows[0]["n_maxima"] == 2
        assert rows[0]["n_minima"] == 1

    def test_gmm_model_selection_structure(self, bimodal):
        rows = tempo.gmm_model_selection(bimodal, [2, 3], random_state=0)
        assert [r["n_components"] for r in rows] == [2, 3]
        for r in rows:
            assert np.isfinite(r["bic"])
            assert np.isfinite(r["aic"])
            assert isinstance(r["converged"], bool)

    def test_gmm_model_selection_prefers_two(self, bimodal):
        rows = tempo.gmm_model_selection(bimodal, [1, 2, 3, 4], random_state=0)
        best = min(rows, key=lambda r: r["bic"])
        assert best["n_components"] == 2
