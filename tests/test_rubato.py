"""Rubato feature tests.

Characterization tests for the faithful port of 4-rubato.ipynb. Expected
values were produced by replicating the notebook's cells exactly (genfromtxt
on sperm-whale-dialogues.csv + shipped ornaments.p/rhythms.p). Permutation
nulls in the notebook were UNSEEDED; here they are seeded (config), so tests
assert direction and magnitude, not exact null values.
"""

from pathlib import Path

import numpy as np
import pytest

from coda_core.features import rubato
from coda_core.io import load_legacy_pickle
from coda_core.models import DialogueCoda

ROOT = Path(__file__).resolve().parents[1]
RUBATO_CFG = ROOT / "coda_core" / "configs" / "features" / "rubato.yml"

# Ground truth from replicating 4-rubato.ipynb cells exactly.
MATCHED_PAIRS = 2647
N_ENDS = 1193
N_BUCKETS = 65
REAL_DRIFT_STAT = 0.053802
N_TRIPLES = 2588
TRIPLE_SPEARMAN = 0.567404
N_OVERLAP_PAIRS = 689
OVERLAP_STAT = 0.098503


@pytest.fixture(scope="module")
def cfg():
    return rubato.load_rubato_config(RUBATO_CFG)


@pytest.fixture(scope="module")
def ornaments():
    return list(load_legacy_pickle("project-ceti/sw-combinatoriality/data/ornaments.p"))


@pytest.fixture(scope="module")
def rhythms():
    return list(load_legacy_pickle("project-ceti/sw-combinatoriality/data/rhythms.p"))


@pytest.fixture(scope="module")
def pairs(dialogues, ornaments, cfg):
    return rubato.pair_consecutive(dialogues.codas, ornaments, cfg)


def _dialogue(rows):
    """Minimal DialogueCoda list from (whale, ts_to, duration, n_clicks)."""
    return [
        DialogueCoda(
            rec=f"file{r[0]}{i:03d}",
            n_clicks=r[3],
            duration=r[2],
            icis=np.full(max(r[3] - 1, 0), r[2] / max(r[3] - 1, 1)),
            whale=r[0],
            ts_to=r[1],
        )
        for i, r in enumerate(rows)
    ]


class TestPairConsecutive:
    def test_real_data_counts(self, pairs):
        matched, n_ends = pairs
        assert len(matched) == MATCHED_PAIRS
        assert n_ends == N_ENDS

    def test_synthetic_matching_rules(self, cfg):
        # 0: whale 1 coda; 1: whale 2 (breaks whale match); 2: whale 1 again
        # within 6s and <3 click diff -> 0 pairs with 2 (lookahead skips 1).
        # Row 3 is a sentinel (other session): the notebook's row guard means
        # the last data row can never be a follow-up partner.
        codas = _dialogue(
            [(1, 0.0, 0.5, 5), (2, 1.0, 0.5, 5), (1, 3.0, 0.6, 6), (9, 9.0, 0.5, 5)]
        )
        codas[3] = DialogueCoda(rec="zzzzz9", n_clicks=5, duration=0.5,
                                icis=np.full(4, 0.1), whale=9, ts_to=9.0)
        matched, n_ends = rubato.pair_consecutive(codas, [0, 0, 0, 0], cfg)
        assert len(matched) == 1
        assert matched[0].curr_duration == 0.5
        assert matched[0].next_duration == 0.6
        assert matched[0].index == 0
        assert n_ends == 3  # rows 1, 2, 3 find no follow-up

    def test_synthetic_time_and_click_gates(self, cfg):
        # Row 1 is 7.5s later (fails <6s) and row 2 has 4 extra clicks
        # (fails <3): row 0 finds no partner. Row 3: sentinel (other session).
        codas = _dialogue(
            [(1, 0.0, 0.5, 5), (1, 7.5, 0.5, 5), (1, 8.0, 0.5, 9), (9, 9.0, 0.5, 5)]
        )
        codas[3] = DialogueCoda(rec="zzzzz9", n_clicks=5, duration=0.5,
                                icis=np.full(4, 0.1), whale=9, ts_to=9.0)
        matched, n_ends = rubato.pair_consecutive(codas, [0, 0, 0, 0], cfg)
        assert len(matched) == 0
        assert n_ends == 4

    def test_ornament_correction(self, cfg):
        # Ornamented coda: duration includes the ornament ICI; pairing must
        # subtract ornament_ici (column ICI_n) before recording the pair.
        # Row 2: sentinel (other session), keeps row 1 pairable.
        codas = [
            DialogueCoda(rec="samexx0", n_clicks=5, duration=0.9,
                         icis=np.full(4, 0.2), whale=1, ts_to=0.0,
                         ornament_ici=0.4),
            DialogueCoda(rec="samexx1", n_clicks=5, duration=0.5,
                         icis=np.full(4, 0.1), whale=1, ts_to=3.0),
            DialogueCoda(rec="zzzzz92", n_clicks=5, duration=0.5,
                         icis=np.full(4, 0.1), whale=9, ts_to=9.0),
        ]
        matched, _ = rubato.pair_consecutive(codas, [1, 0, 0], cfg)
        assert matched[0].curr_duration == pytest.approx(0.5)  # 0.9 - 0.4
        assert matched[0].next_duration == pytest.approx(0.5)


class TestBuckets:
    def test_bucket_count(self, dialogues, rhythms, cfg):
        buckets = rubato.build_buckets(
            dialogues.codas, rhythms, cfg["tempo_cutoffs"]
        )
        assert len(buckets) == N_BUCKETS

    def test_bucket_key_format(self, dialogues, rhythms, cfg):
        buckets = rubato.build_buckets(
            dialogues.codas, rhythms, cfg["tempo_cutoffs"]
        )
        for key, values in buckets.items():
            rid, tclass = key.split("-")
            assert 0 <= int(rid) <= 17
            assert 0 <= int(tclass) <= 4
            assert all(isinstance(v, float) for v in values)


class TestDriftStatistic:
    def test_real_data_value(self, pairs):
        matched, _ = pairs
        assert rubato.drift_statistic(matched) == pytest.approx(
            REAL_DRIFT_STAT, abs=1e-5
        )

    def test_null_exceeds_real(self, pairs, dialogues, rhythms, cfg):
        """Seeded permutation null: real drift must sit below the null
        distribution (whales drift less than chance)."""
        matched, _ = pairs
        buckets = rubato.build_buckets(
            dialogues.codas, rhythms, cfg["tempo_cutoffs"]
        )
        result = rubato.drift_permutation_test(
            matched, buckets, rhythms, cfg["tempo_cutoffs"],
            n_iter=500, random_state=42,
        )
        assert result["observed"] == pytest.approx(REAL_DRIFT_STAT, abs=1e-5)
        assert result["null_mean"] > result["observed"]
        assert result["quantile"] < 0.05


class TestQuantile:
    def test_exact_port(self):
        # (position + 1) / n semantics, including the >1 quirk when the value
        # exceeds every null sample.
        assert rubato.permutation_quantile(0.5, [0.1, 0.2, 0.3]) == pytest.approx(4 / 3)
        assert rubato.permutation_quantile(0.05, [0.1, 0.2, 0.3]) == pytest.approx(1 / 3)
        assert rubato.permutation_quantile(0.2, [0.1, 0.2, 0.3]) == pytest.approx(2 / 3)


class TestTriples:
    def test_real_data(self, dialogues, cfg):
        from scipy.stats import spearmanr

        val_x, val_y = rubato.coda_triples(
            dialogues.codas, cfg["triples"]["max_time_span_s"]
        )
        assert len(val_x) == N_TRIPLES
        coef, p = spearmanr(val_x, val_y)
        assert coef == pytest.approx(TRIPLE_SPEARMAN, abs=1e-5)
        assert p < 1e-100


class TestOverlappingPairs:
    def test_real_data(self, dialogues, ornaments, cfg):
        pairs = rubato.overlapping_pairs(
            dialogues.codas, ornaments, cfg["overlap"]["max_duration_diff_s"]
        )
        assert len(pairs) == N_OVERLAP_PAIRS
        stat = rubato.overlap_statistic(pairs)
        assert stat == pytest.approx(OVERLAP_STAT, abs=1e-5)

    def test_synthetic_overlap_detection(self, cfg):
        # Row 0 [0s, 0.8s] overlaps row 1 starting at 0.5s; row 2 is separate.
        # All rows share a session root (the notebook gates on file root).
        rows = _dialogue([(1, 0.0, 0.8, 5), (2, 0.5, 0.7, 5), (1, 5.0, 0.5, 5)])
        codas = [
            DialogueCoda(rec=f"samexx{i}", n_clicks=c.n_clicks,
                         duration=c.duration, icis=c.icis, whale=c.whale,
                         ts_to=c.ts_to)
            for i, c in enumerate(rows)
        ]
        pairs = rubato.overlapping_pairs(codas, [0, 0, 0], 0.3)
        assert len(pairs) == 1
        assert pairs[0].prev_duration == 0.8
        assert pairs[0].curr_duration == 0.7
        assert pairs[0].index == 1

    def test_ornamented_rows_excluded(self, cfg):
        rows = _dialogue([(1, 0.0, 0.8, 5), (2, 0.5, 0.7, 5)])
        codas = [
            DialogueCoda(rec=f"samexx{i}", n_clicks=c.n_clicks,
                         duration=c.duration, icis=c.icis, whale=c.whale,
                         ts_to=c.ts_to)
            for i, c in enumerate(rows)
        ]
        assert rubato.overlapping_pairs(codas, [1, 0], 0.3) == []
        assert rubato.overlapping_pairs(codas, [0, 1], 0.3) == []

    def test_null_exceeds_real(self, dialogues, ornaments, rhythms, cfg):
        pairs = rubato.overlapping_pairs(
            dialogues.codas, ornaments, cfg["overlap"]["max_duration_diff_s"]
        )
        buckets = rubato.build_buckets(
            dialogues.codas, rhythms, cfg["tempo_cutoffs"]
        )
        result = rubato.overlap_permutation_test(
            pairs, buckets, rhythms, cfg["tempo_cutoffs"],
            n_iter=500, random_state=42,
        )
        assert result["observed"] == pytest.approx(OVERLAP_STAT, abs=1e-5)
        assert result["null_mean"] > result["observed"]
        assert result["quantile"] < 0.05
