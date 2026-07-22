"""Typed data models for coda datasets."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Coda:
    """One annotated coda from DominicaCodas.csv (DSWP annotations)."""

    coda_num: str
    date: str
    n_clicks: int
    duration: float
    icis: np.ndarray  # inter-click intervals, length n_clicks - 1
    coda_type: str  # traditional timing-based type, e.g. "1+1+3", "5R1"
    clan: str  # vocal clan, e.g. "EC1", "EC2"
    unit: str  # social unit name
    unit_num: str
    whale_id: str  # individual identifier (IDN column)


@dataclass(frozen=True)
class DialogueCoda:
    """One coda within a dialogue exchange (sperm-whale-dialogues.csv)."""

    rec: str  # recording/file identifier
    n_clicks: int
    duration: float
    icis: np.ndarray  # inter-click intervals, length n_clicks - 1
    whale: int  # integer whale id within the dialogue dataset
    ts_to: float  # timestamp (seconds) of the coda within the recording
    # ICI between the last click and an ornament (extra) click, when present
    # in the raw row (column ICI_{n_clicks}). nClicks does NOT count the
    # ornament click; the rubato notebook subtracts this from duration to
    # de-ornament a coda. 0.0 when the row has no such column value.
    ornament_ici: float = 0.0

    @property
    def file_root(self) -> str:
        """First 6 chars of the recording id; groups codas into one session.

        Mirrors the notebooks' `file_names[i][:6]` convention.
        """
        return self.rec[:6]


@dataclass
class CodaCorpus:
    """A loaded DominicaCodas.csv dataset."""

    codas: list[Coda] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.codas)

    def filter(self, *, clan: str | None = None, whale_id: str | None = None) -> "CodaCorpus":
        out = self.codas
        if clan is not None:
            out = [c for c in out if c.clan == clan]
        if whale_id is not None:
            out = [c for c in out if c.whale_id == whale_id]
        return CodaCorpus(out)


@dataclass
class DialogueCorpus:
    """A loaded sperm-whale-dialogues.csv dataset, in recorded order."""

    codas: list[DialogueCoda] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.codas)
