"""Navigation tests on a synthetic dialogue, plus invariants on real data."""

import numpy as np

from coda_core.models import DialogueCoda
from coda_core.navigation import (
    block_conversations,
    interrupted,
    next_coda,
    previous_coda,
)


def _mk(root: str, whale: int, t: float, dur: float = 1.0) -> DialogueCoda:
    return DialogueCoda(
        rec=root + "_rest", n_clicks=5, duration=dur,
        icis=np.full(4, dur / 4), whale=whale, ts_to=t,
    )


# Session AAA: whale 1 at t=0, whale 2 at t=0.5 (overlaps), whale 1 at t=5.
# Session BBB: whale 1 at t=0.
CODAS = [
    _mk("AAAAAA", 1, 0.0, dur=2.0),   # 0
    _mk("AAAAAA", 2, 0.5),            # 1 — starts inside coda 0's window
    _mk("AAAAAA", 1, 5.0),            # 2
    _mk("BBBBBB", 1, 0.0),            # 3 — different session
]


class TestNextPrevious:
    def test_next_same_whale(self):
        assert next_coda(CODAS, 0) == 2  # skips whale 2's coda

    def test_next_none_at_end(self):
        assert next_coda(CODAS, 2) == -1  # session BBB is a different file root

    def test_previous_same_whale(self):
        assert previous_coda(CODAS, 2) == 0

    def test_previous_none(self):
        assert previous_coda(CODAS, 0) == -1
        assert previous_coda(CODAS, 1) == -1  # whale 2 appears only once

    def test_out_of_range(self):
        assert next_coda(CODAS, -1) == -1
        assert next_coda(CODAS, 99) == -1


class TestInterrupted:
    def test_overlap_detected(self):
        assert interrupted(CODAS, 0) == 1  # coda 1 starts at 0.5, inside [0, 2]

    def test_no_overlap(self):
        assert interrupted(CODAS, 1) == -1  # next starts at 5.0, after [0.5, 1.5]

    def test_last_row(self):
        assert interrupted(CODAS, 3) == -1


class TestBlockConversations:
    def test_gap_splits_block(self):
        codas = [
            _mk("AAAAAA", 1, 0.0),
            _mk("AAAAAA", 2, 1.0),
            _mk("AAAAAA", 1, 20.0),   # gap 19 > max_gap -> new block
            _mk("BBBBBB", 1, 25.0),   # new session -> new block
        ]
        blocks = block_conversations(codas, max_gap_s=8.0)
        assert blocks == [[0, 1], [2], [3]]

    def test_single_block_when_dense(self):
        codas = [_mk("AAAAAA", 1, float(t)) for t in (0, 2, 4, 6)]
        assert block_conversations(codas, max_gap_s=8.0) == [[0, 1, 2, 3]]


class TestRealDataInvariants:
    def test_next_previous_inverse(self, dialogues):
        codas = dialogues.codas
        checked = 0
        for i in range(len(codas)):
            j = next_coda(codas, i)
            if j != -1:
                assert previous_coda(codas, j) == i
                checked += 1
        assert checked > 1000  # exercised broadly, not just a corner case

    def test_interrupted_implies_adjacent(self, dialogues):
        codas = dialogues.codas
        for i in range(len(codas) - 1):
            j = interrupted(codas, i)
            assert j in (-1, i + 1)

    def test_blocks_cover_all_rows(self, dialogues):
        blocks = block_conversations(dialogues.codas, max_gap_s=12.0)
        flat = [i for block in blocks for i in block]
        assert flat == list(range(len(dialogues)))
