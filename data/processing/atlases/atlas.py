"""Locate and load parcellation atlases registered by the project."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
ATLAS_DIRECTORY = Path(__file__).resolve().parent
INVENTORY_PATH = ATLAS_DIRECTORY / "atlas_inventory.csv"

INVENTORY_COLUMNS = [
    "filename",
    "filetype",
    "path",
    "atlas_family",
    "type",
    "coverage",
    "mesh_or_volume",
    "coordinate_space",
    "origin",
    "resolution",
    "n_rois",
    "target_modality",
    "source",
]

VALID_COVERAGE = {"cortical", "subcortical", "full-brain"}

NETWORKS = (
    "Cont",
    "Default",
    "DorsAttn",
    "Limbic",
    "SalVentAttn",
    "SomMot",
    "Vis",
    "Subcortex",
)


# ============================================================================
# Networks
# ============================================================================
def region_network(region_name: str) -> str:
    """
    Return the network of one Schaefer-Tian region from its name.

    Cortical names carry their Yeo-7 network, as in ``7Networks_LH_Vis_1``.
    Every other region is subcortical and belongs to ``Subcortex``.

    Parameters
    ----------
    region_name : str
        Region name as stored in the atlas.

    Returns
    -------
    str
        One of :data:`NETWORKS`.
    """
    if region_name.startswith("7Networks_"):
        network = region_name.split("_")[2]
        if network not in NETWORKS:
            raise ValueError(f"Unknown network in region name: {region_name}")
        return network
    return "Subcortex"


# ============================================================================
# Atlas registry
# ============================================================================
@dataclass(frozen=True)
class AtlasEntry:
    """One validated atlas-inventory entry with its resolved local path."""

    filename: str
    filetype: str
    path: Path
    atlas_family: str
    atlas_type: str
    coverage: str
    mesh_or_volume: str
    coordinate_space: str
    origin: str
    resolution: int
    n_rois: int
    target_modality: str
    source: str


def _validate_inventory(inventory: pd.DataFrame, path: Path) -> None:
    """Validate the atlas-inventory schema and identifying values."""
    if inventory.columns.tolist() != INVENTORY_COLUMNS:
        missing = set(INVENTORY_COLUMNS).difference(inventory.columns)
        unexpected = set(inventory.columns).difference(INVENTORY_COLUMNS)
        raise ValueError(
            f"Atlas inventory schema does not match: {path}. "
            f"Missing: {sorted(missing)}; "
            f"unexpected: {sorted(unexpected)}"
        )

    if inventory.empty:
        raise ValueError(f"Atlas inventory contains no records: {path}")

    missing_values = inventory.isna()
    blank_values = inventory.eq("")
    if (missing_values | blank_values).any(axis=None):
        raise ValueError(
            f"Atlas inventory contains missing required values: {path}"
        )

    if inventory["filename"].duplicated().any():
        duplicates = sorted(
            inventory.loc[
                inventory["filename"].duplicated(keep=False),
                "filename",
            ].unique()
        )
        raise ValueError(
            f"Atlas inventory contains duplicate filenames: {duplicates}"
        )

    invalid_coverage = set(inventory["coverage"]).difference(VALID_COVERAGE)
    if invalid_coverage:
        raise ValueError(
            "Atlas inventory contains invalid coverage values: "
            f"{sorted(invalid_coverage)}"
        )

    for column in ("resolution", "n_rois"):
        values = pd.to_numeric(inventory[column], errors="coerce")
        if values.isna().any() or (values <= 0).any():
            raise ValueError(
                f"Atlas inventory column {column!r} must contain "
                "positive integers."
            )
        if (values % 1 != 0).any():
            raise ValueError(
                f"Atlas inventory column {column!r} must contain integers."
            )


def load_inventory(
    path: str | Path | None = None,
) -> pd.DataFrame:
    """
    Load and validate the atlas inventory.

    Parameters
    ----------
    path : str or pathlib.Path, optional
        Path to the atlas inventory CSV. Defaults to the project inventory.

    Returns
    -------
    pd.DataFrame
        Validated atlas records.

    Raises
    ------
    FileNotFoundError
        If the inventory does not exist.
    ValueError
        If the inventory is empty or invalid.
    RuntimeError
        If the inventory cannot be loaded for another reason.
    """
    path = INVENTORY_PATH if path is None else Path(path)

    try:
        inventory = pd.read_csv(path)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Atlas inventory not found: {path}"
        ) from error
    except pd.errors.EmptyDataError as error:
        raise ValueError(f"Atlas inventory is empty: {path}") from error
    except Exception as error:
        raise RuntimeError(
            f"Failed to load atlas inventory: {path}"
        ) from error

    _validate_inventory(inventory, path)
    return inventory


def _resolve_project_path(value: str, description: str) -> Path:
    """Resolve one project-relative path without allowing it to escape."""
    relative_path = Path(value)
    if relative_path.is_absolute():
        raise ValueError(f"{description} must be project-relative: {value}")

    project_root = PROJECT_ROOT.resolve()
    resolved_path = (project_root / relative_path).resolve()
    try:
        resolved_path.relative_to(project_root)
    except ValueError:
        raise ValueError(
            f"{description} points outside the project: {value}"
        ) from None

    return resolved_path


def _entry_from_row(row: pd.Series) -> AtlasEntry:
    """Convert one validated inventory row into an AtlasEntry."""
    atlas_path = _resolve_project_path(
        str(Path(str(row["path"])) / str(row["filename"])),
        "Atlas path",
    )

    return AtlasEntry(
        filename=str(row["filename"]),
        filetype=str(row["filetype"]),
        path=atlas_path,
        atlas_family=str(row["atlas_family"]),
        atlas_type=str(row["type"]),
        coverage=str(row["coverage"]),
        mesh_or_volume=str(row["mesh_or_volume"]),
        coordinate_space=str(row["coordinate_space"]),
        origin=str(row["origin"]),
        resolution=int(row["resolution"]),
        n_rois=int(row["n_rois"]),
        target_modality=str(row["target_modality"]),
        source=str(row["source"]),
    )


def _find_entry(name: str, inventory: pd.DataFrame) -> AtlasEntry:
    """Find one atlas in an already validated inventory."""
    if not isinstance(name, str) or not name:
        raise ValueError("Atlas name must be a non-empty string.")

    matches = inventory.loc[inventory["filename"] == name]
    if matches.empty:
        raise KeyError(f"Atlas not found: {name}")

    return _entry_from_row(matches.iloc[0])


def _require_file(path: Path, description: str) -> Path:
    """Return a path after verifying that it is an existing file."""
    if not path.is_file():
        raise FileNotFoundError(f"{description} not found: {path}")
    return path


def get_atlas_paths(names: list[str]) -> dict[str, Path]:
    """Return verified paths for several atlases using one inventory read."""
    if not isinstance(names, list) or any(
        not isinstance(name, str) for name in names
    ):
        raise TypeError("Atlas names must be provided as a list of strings.")
    if len(names) != len(set(names)):
        raise ValueError("Atlas names must be unique.")

    inventory = load_inventory()
    return {
        name: _require_file(
            _find_entry(name, inventory).path,
            "Atlas file",
        )
        for name in names
    }
