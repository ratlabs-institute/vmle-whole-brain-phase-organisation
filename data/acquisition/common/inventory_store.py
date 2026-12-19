"""The machine-local acquisition inventory: a CSV with one row per remote file that has been
fetched and processed, identified by its `s3_key`.
"""

from pathlib import Path

import pandas as pd

def _save_inventory(inventory: pd.DataFrame, path: Path) -> None:
    """Write an inventory through a temporary file."""
    temporary_path = Path(f"{path}.tmp")

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        inventory.to_csv(temporary_path, index=False)
        temporary_path.replace(path)
    except Exception as error:
        raise RuntimeError(f"Failed to save inventory: {path}") from error


def _validate_inventory(inventory: pd.DataFrame, path: Path) -> None:
    """Validate the required key and its uniqueness."""
    if "s3_key" not in inventory.columns:
        raise ValueError(
            f"Inventory is missing the required 's3_key' column: {path}"
        )

    invalid_keys = inventory["s3_key"].isna() | inventory["s3_key"].eq("")
    if invalid_keys.any():
        raise ValueError(f"Inventory contains an empty s3_key: {path}")

    if inventory["s3_key"].duplicated().any():
        raise ValueError(f"Inventory contains duplicate s3_key values: {path}")

def load_inventory(path: str | Path) -> pd.DataFrame:
    """Load an inventory CSV and check that every entry has a unique, non-empty `s3_key`."""
    path = Path(path)

    try:
        inventory = pd.read_csv(path, dtype={"subject_id": str})
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Inventory not found: {path}") from error
    except pd.errors.EmptyDataError as error:
        raise ValueError(f"Inventory is empty: {path}") from error
    except Exception as error:
        raise RuntimeError(f"Failed to load inventory: {path}") from error

    _validate_inventory(inventory, path)
    return inventory


def build_inventory(path: str | Path, columns: list[str]) -> None:
    """Create a new, empty inventory with the given columns, which must include `s3_key`.

    Nothing may exist at `path` yet.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Inventory already exists: {path}")

    if not isinstance(columns, list) or any(
        not isinstance(column, str) for column in columns
    ):
        raise TypeError("Inventory columns must be a list of strings.")
    if not columns:
        raise ValueError("Inventory columns cannot be empty.")
    if len(columns) != len(set(columns)):
        raise ValueError("Inventory columns must be unique.")
    if "s3_key" not in columns:
        raise ValueError("Inventory columns must include 's3_key'.")

    _save_inventory(pd.DataFrame(columns=columns), path)


def update_inventory(
    path: str | Path,
    *,
    record: dict[str, object] | None = None,
    remove_key: str | None = None,
) -> None:
    """Add, replace or remove one entry of an existing inventory.

    Give exactly one of the two. `record`, a complete entry, is added or replaces the entry
    with the same `s3_key`. `remove_key` is the `s3_key` of an existing entry to remove.
    """
    if (record is None) == (remove_key is None):
        raise ValueError("Provide exactly one of record or remove_key.")

    path = Path(path)
    inventory = load_inventory(path)

    if record is not None:
        if not isinstance(record, dict):
            raise TypeError("Inventory record must be a dictionary.")

        expected = set(inventory.columns)
        missing = expected.difference(record)
        unexpected = set(record).difference(expected)
        if missing or unexpected:
            raise ValueError(
                "Inventory record schema does not match. "
                f"Missing: {sorted(missing)}; "
                f"unexpected: {sorted(unexpected)}"
            )

        s3_key = record["s3_key"]
        if not isinstance(s3_key, str) or not s3_key:
            raise ValueError("Inventory record must have a non-empty s3_key.")

        inventory = inventory.loc[inventory["s3_key"] != s3_key]
        new_record = pd.DataFrame([record], columns=inventory.columns)
        inventory = pd.concat([inventory, new_record], ignore_index=True)

    else:
        if not isinstance(remove_key, str) or not remove_key:
            raise ValueError("remove_key must be a non-empty string.")

        matches = inventory["s3_key"] == remove_key
        if not matches.any():
            raise KeyError(f"Inventory entry not found: {remove_key}")
        inventory = inventory.loc[~matches]

    inventory = inventory.sort_values("s3_key", ignore_index=True)
    _save_inventory(inventory, path)
