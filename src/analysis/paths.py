"""Locations in the repository, shared by every study script.

Scripts import these instead of working out paths relative to their own file, so the
studies keep working wherever the repository is cloned.
"""

from __future__ import annotations

import shutil
from pathlib import Path

# This file is src/analysis/paths.py, so the repository root is its third parent.
REPO = Path(__file__).resolve().parents[2]

DATA = REPO / "data"
"""Fetched data and atlases."""

PARCELLATED = DATA / "library" / "hcp_young_adult" / "fmri" / "parcellated"
"""Parcellated HCP time series, one folder per participant (not redistributable)."""

ATLASES = DATA / "processing" / "atlases"
"""The combined Schaefer–Tian atlas and its region tables."""

PAPER_FIGURES = REPO / "paper" / "content" / "figures"
"""Figures included by the paper. Study scripts write the final versions here."""


def publish_figure(source: Path, name: str) -> Path:
    """Copy a finished figure into the paper's figure folder under its paper name."""
    PAPER_FIGURES.mkdir(parents=True, exist_ok=True)
    destination = PAPER_FIGURES / name
    shutil.copy2(source, destination)
    print(f"Published {destination.relative_to(REPO)}")
    return destination
