"""Access to the parcellated HCP 7T recordings used throughout the study.

Each participant folder in data/library/hcp_young_adult/fmri/parcellated holds one HDF5
file per run, with the time series of every atlas the run was parcellated with.
"""

from __future__ import annotations

import re
from pathlib import Path

import h5py
import numpy as np

from .paths import PARCELLATED

ATLAS = "Schaefer7Networks-Tian_400parcels-S3_dense-fsLR32k"
"""The combined Schaefer 400 (7-network version) and Tian S3 atlas: 450 regions."""
ATLASES = [ATLAS]

RUN_LABELS = ["R1", "R2", "R3", "R4", "M1", "M2", "M3", "M4"]
"""The four 7T resting-state runs (R) and the four 7T movie-watching runs (M)."""

CONDITIONS = {"rest": RUN_LABELS[:4], "movie": RUN_LABELS[4:]}
RUN_TO_CONDITION = {run: condition for condition, runs in CONDITIONS.items() for run in runs}

DT = 1.0
"""The 7T repetition time, in seconds."""


def find_subjects() -> list[str]:
    """Return every participant with all four rest runs, all four movie runs, and the atlas."""
    subjects = []
    for subject_dir in sorted(PARCELLATED.iterdir()):
        names = [f.name for f in subject_dir.glob("*.h5")]
        rest_runs = sum(1 for n in names if n.startswith("rfMRI_REST") and "_7T_" in n)
        movie_runs = sum(1 for n in names if n.startswith("tfMRI_MOVIE"))
        if rest_runs < 4 or movie_runs < 4:
            continue
        runs = find_runs(subject_dir.name)
        if len(runs) < 8:
            continue
        with h5py.File(runs[0][1], "r") as f:
            if all(atlas in f for atlas in ATLASES):
                subjects.append(subject_dir.name)
    return subjects


def find_runs(subject: str) -> list[tuple[str, Path]]:
    """Return every 7T rest and movie run of a participant as (label, path)."""
    runs = {}
    for f in sorted((PARCELLATED / subject).glob("*.h5")):
        match = re.search(r"(REST|MOVIE)(\d)_7T_(AP|PA)", f.name)
        if match is None:
            continue
        prefix = "R" if match.group(1) == "REST" else "M"
        runs[f"{prefix}{match.group(2)}"] = f
    return [(label, runs[label]) for label in RUN_LABELS if label in runs]


def load(path: Path, atlas: str = ATLAS) -> np.ndarray:
    """Return one run's region time series (timepoints x regions) for one atlas."""
    with h5py.File(path, "r") as f:
        return f[atlas]["data"][:]


def atlas_label(atlas: str = ATLAS) -> str:
    """Return the short label used for an atlas in result tables ("Schaefer400")."""
    parcels = atlas.split("Tian_")[1].split("parcels")[0]
    return f"Schaefer{parcels}"
