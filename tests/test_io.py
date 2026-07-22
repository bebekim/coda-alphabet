"""Loader tests: row counts and column contracts against the real datasets."""

import numpy as np


class TestCodasLoader:
    def test_row_count(self, codas):
        assert len(codas) == 8719

    def test_clan_counts(self, codas):
        assert len(codas.filter(clan="EC1")) == 7770
        assert len(codas.filter(clan="EC2")) == 949

    def test_unique_whales(self, codas):
        assert len({c.whale_id for c in codas.codas}) == 36

    def test_unique_coda_types(self, codas):
        assert len({c.coda_type for c in codas.codas}) == 35

    def test_ici_length_matches_nclicks(self, codas):
        for c in codas.codas:
            assert len(c.icis) == max(c.n_clicks - 1, 0)

    def test_ici_sums_match_duration(self, codas):
        # Duration is documented as the sum of the ICIs (allow annotation slack).
        for c in codas.codas[:200]:
            if len(c.icis):
                assert abs(float(np.sum(c.icis)) - c.duration) < 0.5


class TestDialoguesLoader:
    def test_row_count(self, dialogues):
        assert len(dialogues) == 3840

    def test_ici_length_matches_nclicks(self, dialogues):
        for c in dialogues.codas:
            assert len(c.icis) == max(c.n_clicks - 1, 0)

    def test_file_root_convention(self, dialogues):
        for c in dialogues.codas[:100]:
            assert c.file_root == c.rec[:6]
