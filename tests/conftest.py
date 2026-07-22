"""Shared fixtures: load each dataset once per test session."""

from pathlib import Path

import pytest

from coda_core.io import load_codas, load_dialogues

CONFIGS = Path(__file__).resolve().parents[1] / "coda_core" / "configs" / "sources"


@pytest.fixture(scope="session")
def codas():
    return load_codas(CONFIGS / "dswp_codas.yml")


@pytest.fixture(scope="session")
def dialogues():
    return load_dialogues(CONFIGS / "dswp_dialogues.yml")
