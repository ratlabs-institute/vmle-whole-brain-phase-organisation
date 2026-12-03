"""
Fetch and parcellate the fMRI data used in the paper.

Selects every HCP Young Adult participant with both 7T resting-state and 7T movie-watching
fMRI in the catalogue (data/acquisition/hcp_young_adult/catalog.py), and fetches their 7T
rest and movie runs (ICA-FIX cleaned, 2 mm, MSMSulc), parcellating each with the
Schaefer 400 + Tian S3 atlas as it is fetched. The parcellated time series are saved in
data/library/hcp_young_adult/fmri/parcellated/. Needs HCP S3 credentials in .env.

Usage
-----
    python fetch_data.py --dry-run    # only show what would be fetched
    python fetch_data.py
"""

import argparse
import sys

import pandas as pd

from analysis.paths import REPO

# The HCP acquisition code lives in data/acquisition/hcp_young_adult/.
sys.path.insert(0, str(REPO / "data" / "acquisition" / "hcp_young_adult"))

import catalog  # noqa: E402
import fetch  # noqa: E402


ATLAS = "Schaefer7Networks-Tian_400parcels-S3_dense-fsLR32k.dlabel.nii"

# ============================================================================
# Selection
# ============================================================================
def select_subjects(fmri: pd.DataFrame) -> set[str]:
    """Return the subjects with both 7T rest and 7T movie fMRI."""
    seven_tesla = fmri[fmri["field_strength"] == "7T"]
    rest = seven_tesla.loc[seven_tesla["paradigm"] == "rest", "subject_id"]
    movie = seven_tesla.loc[seven_tesla["paradigm"] == "movie", "subject_id"]
    return set(rest) & set(movie)


def select_fmri(fmri: pd.DataFrame, subjects: set[str]) -> pd.DataFrame:
    """Return 7T rest and 7T movie runs of the chosen subjects."""
    runs = (fmri["field_strength"] == "7T") & fmri["paradigm"].isin(
        ["rest", "movie"]
    )
    return fmri[
        runs
        & fmri["subject_id"].isin(subjects)
        & fmri["cleaned"]
        & (fmri["resolution"] == "2mm")
        & (fmri["alignment"] == "MSMSulc")
    ]


# ============================================================================
# Command line
# ============================================================================
def main() -> None:
    """Fetch the 7T rest and movie fMRI of every selected participant."""
    parser = argparse.ArgumentParser(
        description="Fetch the data used in the first experiment."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only show what would be fetched.",
    )
    options = parser.parse_args()

    fmri = catalog.load_catalog("fmri")
    subjects = select_subjects(fmri)
    print(f"{len(subjects)} subjects with 7T rest and 7T movie.")
    files = select_fmri(fmri, subjects)

    fetch.fetch("fmri", files, [ATLAS], dry_run=options.dry_run)


if __name__ == "__main__":
    main()
