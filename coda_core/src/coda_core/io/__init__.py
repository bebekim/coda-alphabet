"""Loaders for coda datasets, driven by source configs.

Configs declare the file path (relative to the project-ceti workspace root,
or absolute) and the column contract. Loaders validate the contract before
parsing so schema drift in upstream data fails loudly.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from coda_core.models import Coda, CodaCorpus, DialogueCoda, DialogueCorpus

# Workspace root = parent of the coda-alphabet project directory.
WORKSPACE_ROOT = Path(__file__).resolve().parents[5]


def load_source_config(config_path: str | Path) -> dict[str, Any]:
    with open(config_path) as f:
        return yaml.safe_load(f)


def _resolve(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (WORKSPACE_ROOT / p).resolve()


def _validate_columns(df: pd.DataFrame, contract: dict[str, str], source: str) -> None:
    missing = [c for c in contract if c not in df.columns]
    if missing:
        raise ValueError(
            f"{source}: columns missing from data: {missing}. "
            f"Found: {list(df.columns)}. Check the source config contract."
        )


def load_codas(config_path: str | Path) -> CodaCorpus:
    """Load DominicaCodas.csv per its source config."""
    cfg = load_source_config(config_path)
    path = _resolve(cfg["path"])
    contract = cfg["columns"]
    df = pd.read_csv(path, encoding="utf-8-sig")
    _validate_columns(df, contract, cfg["name"])

    ici_cols = [c for c in contract if c.startswith("ICI")]
    codas: list[Coda] = []
    for row in df.itertuples(index=False):
        rec = row._asdict()
        n = int(rec["nClicks"])
        icis = np.array(
            [float(rec[c]) for c in ici_cols[: max(n - 1, 0)]], dtype=float
        )
        codas.append(
            Coda(
                coda_num=str(rec["codaNUM2018"]),
                date=str(rec["Date"]),
                n_clicks=n,
                duration=float(rec["Duration"]),
                icis=icis,
                coda_type=str(rec["CodaType"]),
                clan=str(rec["Clan"]),
                unit=str(rec["Unit"]),
                unit_num=str(rec["UnitNum"]),
                whale_id=str(rec["IDN"]),
            )
        )
    return CodaCorpus(codas)


def load_dialogues(config_path: str | Path) -> DialogueCorpus:
    """Load sperm-whale-dialogues.csv per its source config."""
    cfg = load_source_config(config_path)
    path = _resolve(cfg["path"])
    contract = cfg["columns"]
    df = pd.read_csv(path, encoding="utf-8-sig")
    _validate_columns(df, contract, cfg["name"])

    ici_cols = [c for c in contract if c.startswith("ICI")]
    codas: list[DialogueCoda] = []
    for row in df.itertuples(index=False):
        rec = row._asdict()
        n = int(rec["nClicks"])
        icis = np.array(
            [float(rec[c]) for c in ici_cols[: max(n - 1, 0)]], dtype=float
        )
        # Column ICI_n: gap to a possible ornament click (0-padded if absent).
        ornament_ici = float(rec[ici_cols[n - 1]]) if 0 < n <= len(ici_cols) else 0.0
        codas.append(
            DialogueCoda(
                rec=str(rec["REC"]),
                n_clicks=n,
                duration=float(rec["Duration"]),
                icis=icis,
                whale=int(rec["Whale"]),
                ts_to=float(rec["TsTo"]),
                ornament_ici=ornament_ici,
            )
        )
    return DialogueCorpus(codas)


def load_legacy_pickle(path_str: str) -> Any:
    """Read a precomputed artifact from the original repo (rhythms.p etc.).

    Legacy-compatibility only: the rewrite regenerates these from CSV;
    this exists so parity tests can compare against the shipped artifacts.
    """
    with open(_resolve(path_str), "rb") as f:
        return pickle.load(f)
