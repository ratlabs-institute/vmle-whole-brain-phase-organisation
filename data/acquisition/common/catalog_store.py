"""Catalog storage and update. A catalog is a CSV with one row per remote file."""

from collections.abc import Callable
import os
import pandas as pd

def load_catalog(path: str) -> pd.DataFrame:
    """Load a catalog CSV with subject IDs as strings, and check it has a `subject_id` column."""
    try:
        catalog = pd.read_csv(path, dtype={"subject_id": str})
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Catalog not found: {path}"
        ) from error

    except pd.errors.EmptyDataError as error:
        raise ValueError(
            f"Catalog is empty: {path}"
        ) from error

    except Exception as error:
        raise RuntimeError(
            f"Failed to load catalog: {path}"
        ) from error

    if "subject_id" not in catalog.columns:
        raise ValueError(
            f"Catalog is missing the required 'subject_id' column: {path}"
        )

    return catalog


def save_catalog(catalog: pd.DataFrame, path: str) -> None:
    """Write a catalog to a temporary file and then replace the old one, so updates are atomic."""
    directory = os.path.dirname(os.path.abspath(path))
    temporary_path = path + ".tmp"

    try:
        os.makedirs(directory, exist_ok=True)
    except OSError as error:
        raise RuntimeError(
            f"Failed to create catalog directory: {directory}"
        ) from error

    try:
        catalog.to_csv(temporary_path, index=False)
    except Exception as error:
        raise RuntimeError(
            f"Failed to write temporary catalog: {temporary_path}"
        ) from error

    try:
        os.replace(temporary_path, path)
    except OSError as error:
        raise RuntimeError(
            f"Failed to replace catalog with temporary file: {path}"
        ) from error

def _validate_inputs(
    columns: list[str],
    subjects: list[str],
    discover: Callable[[str], list[dict]],
) -> None:
    """Validate the schema and subject list used for discovery."""
    required_columns = {"subject_id", "s3_key"}

    if not isinstance(columns, list) or any(
        not isinstance(column, str) for column in columns
    ):
        raise TypeError("Catalog columns must be provided as a list of strings.")

    if len(columns) != len(set(columns)):
        raise ValueError("Catalog columns must be unique.")

    missing_columns = required_columns.difference(columns)
    if missing_columns:
        raise ValueError(
            f"Catalog columns are missing: {sorted(missing_columns)}"
        )

    if not isinstance(subjects, list) or any(
        not isinstance(subject_id, str) for subject_id in subjects
    ):
        raise TypeError("Subject IDs must be provided as a list of strings.")

    if len(subjects) != len(set(subjects)):
        raise ValueError("Subject IDs must be unique.")

    if not callable(discover):
        raise TypeError("discover must be callable.")


def _discover_rows(
    columns: list[str],
    subjects: list[str],
    discover: Callable[[str], list[dict]],
) -> tuple[list[dict], set[str], list[str]]:
    """Discover and validate rows, without stopping after a subject failure."""
    rows = []
    updated = set()
    failed = []
    total = len(subjects)
    expected_columns = set(columns)

    for index, subject_id in enumerate(subjects, start=1):
        try:
            found = discover(subject_id)

            if not isinstance(found, list):
                raise TypeError(
                    "discover() must return a list of row dictionaries."
                )

            for row_number, row in enumerate(found, start=1):
                if not isinstance(row, dict):
                    raise TypeError(
                        f"Discovered row {row_number} is not a dictionary."
                    )

                missing = expected_columns.difference(row)
                if missing:
                    raise ValueError(
                        f"Discovered row {row_number} is missing columns: "
                        f"{sorted(missing)}"
                    )

                unexpected = set(row).difference(expected_columns)
                if unexpected:
                    raise ValueError(
                        f"Discovered row {row_number} has unexpected columns: "
                        f"{sorted(unexpected)}"
                    )

                if row["subject_id"] != subject_id:
                    raise ValueError(
                        f"Discovered row {row_number} belongs to subject "
                        f"{row['subject_id']!r}, expected {subject_id!r}."
                    )

            rows.extend(found)
            updated.add(subject_id)

        except Exception as error:
            print(f"  failed {subject_id}: {error}")
            failed.append(subject_id)

        if index % 10 == 0 or index == total:
            print(f"  {index}/{total} subjects")

    return rows, updated, failed


def _prepare_catalog(catalog: pd.DataFrame) -> pd.DataFrame:
    """Validate catalog keys and return rows in a stable order."""
    duplicates = catalog.duplicated(
        subset=["subject_id", "s3_key"],
        keep=False,
    )
    if duplicates.any():
        duplicate_rows = catalog.loc[
            duplicates, ["subject_id", "s3_key"]
        ]
        raise ValueError(
            "Catalog contains duplicate subject_id and s3_key pairs:\n"
            f"{duplicate_rows.to_string(index=False)}"
        )

    return catalog.sort_values(
        ["subject_id", "s3_key"],
        ignore_index=True,
    )

def build_catalog(
    path: str,
    columns: list[str],
    subjects: list[str],
    discover: Callable[[str], list[dict]],
) -> list[str]:
    """Build and save a new catalog, and return the subjects whose discovery failed.

    `discover` returns one subject's rows as dictionaries with exactly `columns` as keys.
    Nothing may exist at `path` yet.
    """
    if os.path.exists(path):
        raise FileExistsError(f"Catalog already exists: {path}")

    _validate_inputs(columns, subjects, discover)
    rows, _, failed = _discover_rows(columns, subjects, discover)
    catalog = _prepare_catalog(pd.DataFrame(rows, columns=columns))

    save_catalog(catalog.convert_dtypes(), path)
    return failed

def update_catalog(
    path: str,
    columns: list[str],
    subjects: list[str],
    discover: Callable[[str], list[dict]],
) -> list[str]:
    """Update the given subjects in an existing catalog, and return those that failed.

    Rows of successfully queried subjects are replaced. Rows of subjects that are not
    queried, or whose discovery fails, are kept.
    """
    _validate_inputs(columns, subjects, discover)
    old = load_catalog(path)

    expected_columns = set(columns)
    missing_columns = expected_columns.difference(old.columns)
    unexpected_columns = set(old.columns).difference(expected_columns)
    if missing_columns or unexpected_columns:
        raise ValueError(
            "Existing catalog schema does not match the expected schema. "
            f"Missing: {sorted(missing_columns)}; "
            f"unexpected: {sorted(unexpected_columns)}"
        )
    old = _prepare_catalog(old)

    rows, updated, failed = _discover_rows(columns, subjects, discover)
    old = old.loc[~old["subject_id"].isin(updated)]
    new = pd.DataFrame(rows, columns=columns)
    catalog = _prepare_catalog(pd.concat([old, new], ignore_index=True))

    save_catalog(catalog.convert_dtypes(), path)
    return failed
