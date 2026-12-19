"""Read the inventory of HCP Young Adult files that have been fetched and parcellated."""

from pathlib import Path
import sys

import pandas as pd


COMMON_DIRECTORY = Path(__file__).resolve().parents[1] / "common"
sys.path.insert(0, str(COMMON_DIRECTORY))

import catalog
import inventory_store


INVENTORY_COLUMNS = [
    "s3_key",
    "subject_id",
    "filename",
    "atlases",
    "out_path",
    "n_timepoints",
    "tr",
    "duration_s",
    "date",
]


def load_inventory(modality: str) -> pd.DataFrame:
    """Load one modality's inventory, with its catalog columns added.

    An empty inventory is created when none exists yet.
    """
    remote_files = catalog.load_catalog(modality)
    path = catalog.LIBRARY / modality / "inventory.csv"
    if not path.exists():
        inventory_store.build_inventory(path, INVENTORY_COLUMNS)

    inventory = inventory_store.load_inventory(path)
    if inventory.columns.tolist() != INVENTORY_COLUMNS:
        raise ValueError(f"Inventory schema does not match: {path}")

    catalog_columns = [
        column
        for column in remote_files.columns
        if column == "s3_key" or column not in INVENTORY_COLUMNS
    ]
    return inventory.merge(
        remote_files[catalog_columns],
        on="s3_key",
        how="left",
        validate="one_to_one",
    )
