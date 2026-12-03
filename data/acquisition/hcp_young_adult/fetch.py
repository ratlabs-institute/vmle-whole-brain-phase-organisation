"""
Fetch HCP Young Adult timeseries into the library.

The catalog lists every remote file; the inventory lists every file that has been fetched and parcellated.
Callers choose files by passing catalog rows to :func:`fetch`, which downloads each missing file, parcellates it with the requested atlases, saves the result, deletes the raw file, and records it in the inventory.
"""

from datetime import datetime, timezone
from pathlib import Path
import sys

import pandas as pd


ACQUISITION_DIRECTORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ACQUISITION_DIRECTORY / "common"))
sys.path.insert(
    0,
    str(ACQUISITION_DIRECTORY.parent / "processing" / "atlases"),
)

import catalog
import inventory
import inventory_store
from atlas import get_atlas_paths
from remote_parcellate import fetch_and_parcellate, load_atlases
from s3_connection import PROJECT_ROOT, get_s3_client, load_credentials


SOURCE_PREFIX = "HCP"


# ============================================================================
# Selection
# ============================================================================
def _validate_files(files: pd.DataFrame, remote_files: pd.DataFrame) -> None:
    """Require unique catalog rows."""
    if "s3_key" not in files.columns:
        raise ValueError("Files must include the 's3_key' column.")
    if files["s3_key"].duplicated().any():
        raise ValueError("Files contain duplicate s3_key values.")

    unknown = set(files["s3_key"]).difference(remote_files["s3_key"])
    if unknown:
        raise ValueError(
            f"{len(unknown)} files are not in the catalog, "
            f"such as {sorted(unknown)[0]}"
        )


def select_missing(
    files: pd.DataFrame,
    fetched: pd.DataFrame,
    atlas_names: list[str],
) -> pd.DataFrame:
    """
    Return the files not yet in the inventory with all requested atlases.

    Parameters
    ----------
    files : pd.DataFrame
        Catalog rows to fetch.
    fetched : pd.DataFrame
        Output from :func:`inventory.load_inventory`.
    atlas_names : list[str]
        Atlas filenames each file must be parcellated with.

    Returns
    -------
    pd.DataFrame
        The rows of ``files`` that still need fetching.
    """
    done = {
        row.s3_key
        for row in fetched.itertuples(index=False)
        if set(row.atlases.split(";")) >= set(atlas_names)
    }
    return files[~files["s3_key"].isin(done)]


# ============================================================================
# Fetching
# ============================================================================
def _output_path(modality: str, row: pd.Series) -> Path:
    """Return the parcellated output path for one catalog row."""
    stem = row["filename"].removesuffix(".dtseries.nii")
    return (
        catalog.LIBRARY
        / modality
        / "parcellated"
        / row["subject_id"]
        / f"{stem}.h5"
    )


def _inventory_record(
    row: pd.Series,
    atlas_names: list[str],
    out_path: Path,
    n_timepoints: int,
    tr: float,
) -> dict[str, object]:
    """Describe one fetched file as an inventory row."""
    return {
        "s3_key": row["s3_key"],
        "subject_id": row["subject_id"],
        "filename": row["filename"],
        "atlases": ";".join(atlas_names),
        "out_path": out_path.relative_to(PROJECT_ROOT).as_posix(),
        "n_timepoints": n_timepoints,
        "tr": round(tr, 6),
        "duration_s": round(n_timepoints * tr, 1),
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _atlases_per_file(
    todo: pd.DataFrame,
    fetched: pd.DataFrame,
    atlas_names: list[str],
) -> dict[str, list[str]]:
    """
    Return the atlases to parcellate each file with.

    A file that is fetched again keeps the atlases it already has, so adding a new atlas never removes another.
    """
    existing = dict(zip(fetched["s3_key"], fetched["atlases"]))
    per_file = {}
    for s3_key in todo["s3_key"]:
        kept = existing.get(s3_key, "").split(";")
        per_file[s3_key] = atlas_names + [
            name for name in kept if name and name not in atlas_names
        ]
    return per_file


def _clear_directory(directory: Path) -> None:
    """Create a folder, removing files left by an interrupted run."""
    directory.mkdir(parents=True, exist_ok=True)
    for leftover in directory.iterdir():
        leftover.unlink()


def fetch(
    modality: str,
    files: pd.DataFrame,
    atlas_names: list[str],
    dry_run: bool = False,
) -> list[str]:
    """
    Fetch and parcellate the requested catalog rows.

    Files already in the inventory with all requested atlases are skipped.
    A file fetched again for a new atlas keeps the atlases it already has.
    A file that fails is reported and skipped, so one bad file does not stop the rest.

    Parameters
    ----------
    modality : str
        ``"fmri"``.
    files : pd.DataFrame
        Rows of this modality's catalog, as selected by the caller.
    atlas_names : list[str]
        Atlas filenames registered in the atlas inventory.
    dry_run : bool, default=False
        Only report what would be fetched.

    Returns
    -------
    list[str]
        S3 keys of the files that failed.
    """
    if not atlas_names:
        raise ValueError("At least one atlas is required.")

    _validate_files(files, catalog.load_catalog(modality))
    fetched = inventory.load_inventory(modality)
    todo = select_missing(files, fetched, atlas_names)
    directory = catalog.LIBRARY / modality
    inventory_path = directory / "inventory.csv"

    print(
        f"{modality}: {len(files)} files requested, "
        f"{len(files) - len(todo)} already done, {len(todo)} to fetch "
        f"({todo['size_bytes'].sum() / 1e9:.1f} GB)"
    )
    if dry_run or todo.empty:
        return []

    per_file = _atlases_per_file(todo, fetched, atlas_names)
    all_names = list(dict.fromkeys(
        name for names in per_file.values() for name in names
    ))
    credentials = load_credentials(SOURCE_PREFIX)
    client = get_s3_client(credentials)
    atlases = load_atlases(get_atlas_paths(all_names))
    tmp_directory = directory / "tmp"
    _clear_directory(tmp_directory)
    failed = []

    for number, (_, row) in enumerate(todo.iterrows(), start=1):
        out_path = _output_path(modality, row)
        names = per_file[row["s3_key"]]

        try:
            n_timepoints, tr = fetch_and_parcellate(
                client,
                credentials.bucket,
                row["s3_key"],
                {name: atlases[name] for name in names},
                out_path,
                tmp_directory / row["filename"],
                metadata={"subject_id": row["subject_id"]},
            )
            record = _inventory_record(
                row,
                names,
                out_path,
                n_timepoints,
                tr,
            )
            inventory_store.update_inventory(inventory_path, record=record)
        except Exception as error:
            print(f"  failed {row['filename']}: {error}")
            failed.append(row["s3_key"])

        print(f"  {number}/{len(todo)} files")

    print(f"Done. {len(todo) - len(failed)} fetched, {len(failed)} failed.")
    return failed
