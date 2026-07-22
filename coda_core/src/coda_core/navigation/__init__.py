"""Dialogue navigation helpers, ported from the sw-combinatoriality notebooks.

Faithful ports of `getNextCoda`, `getPreviousCoda`, `interrupted`, and the
conversation-blocking loops from 4-rubato.ipynb / 5-ornament.ipynb, generalized
to take explicit arrays instead of notebook globals.
"""

from __future__ import annotations

from coda_core.models import DialogueCoda


def next_coda(codas: list[DialogueCoda], i: int) -> int:
    """Index of the next coda by the same whale in the same recording session.

    Returns -1 if none exists. Port of the notebooks' `getNextCoda`.
    """
    if i < 0 or i >= len(codas):
        return -1
    whale = codas[i].whale
    root = codas[i].file_root
    j = i + 1
    while j < len(codas) and codas[j].file_root == root:
        if codas[j].whale == whale:
            return j
        j += 1
    return -1


def previous_coda(codas: list[DialogueCoda], i: int) -> int:
    """Index of the previous coda by the same whale in the same session.

    Returns -1 if none exists. Port of the notebooks' `getPreviousCoda`.
    """
    if i < 0 or i >= len(codas):
        return -1
    whale = codas[i].whale
    root = codas[i].file_root
    j = i - 1
    while j >= 0 and codas[j].file_root == root:
        if codas[j].whale == whale:
            return j
        j -= 1
    return -1


def interrupted(codas: list[DialogueCoda], i: int) -> int:
    """Index of the coda that temporally overlaps coda i, else -1.

    Port of the notebooks' `interrupted`: returns i+1 when the next row's
    start time falls within coda i's [start, start+duration] window —
    i.e. another whale began vocalizing before coda i finished.
    """
    if i < 0 or i >= len(codas) - 1:
        return -1
    start = codas[i].ts_to
    end = start + codas[i].duration
    nxt = i + 1
    if start <= codas[nxt].ts_to <= end:
        return nxt
    return -1


def block_conversations(
    codas: list[DialogueCoda], max_gap_s: float
) -> list[list[int]]:
    """Group row indices into conversation blocks.

    A block continues while the recording session (file root) is unchanged
    and the gap between consecutive codas is below `max_gap_s`.
    Port of the blocking loop in 5-ornament.ipynb (max_gap_s=8 or 12 there).
    """
    blocks: list[list[int]] = []
    current: list[int] = []
    prev_root: str | None = None
    prev_t = 0.0
    for i, coda in enumerate(codas):
        root = coda.file_root
        if root == prev_root and (coda.ts_to - prev_t) < max_gap_s:
            current.append(i)
        else:
            if current:
                blocks.append(current)
            current = [i]
        prev_root = root
        prev_t = coda.ts_to
    if current:
        blocks.append(current)
    return blocks
