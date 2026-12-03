"""
Rebuild the project's atlas set from pinned public sources.

Usage
-----
    python build_atlases.py [output_directory] [--source-directory PATH]

The output directory defaults to this file's directory. Source downloads are
identified by immutable repository commits and verified with SHA-256 before
use. The build is staged and validated before any published file is replaced.

The build produces every atlas registered in ``atlas_inventory.csv``. To add an
atlas, pin its sources in ``SOURCES``, add a build function, and register it in
the inventory.
"""

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path
import shutil
import tempfile
import urllib.request

import nibabel as nib
import numpy as np
from nibabel import cifti2

from atlas import NETWORKS, load_inventory, region_network


ATLAS_DIRECTORY = Path(__file__).resolve().parent
DEFAULT_SOURCE_DIRECTORY = ATLAS_DIRECTORY / "_sources"
INVENTORY_PATH = ATLAS_DIRECTORY / "atlas_inventory.csv"
INVENTORY_ROOT = Path("data/processing/atlases")
CORTEX_STRUCTURES = {
    "CIFTI_STRUCTURE_CORTEX_LEFT",
    "CIFTI_STRUCTURE_CORTEX_RIGHT",
}

STANDARD_STRUCTURE_SIZES = {
    "CIFTI_STRUCTURE_CORTEX_LEFT": 29_696,
    "CIFTI_STRUCTURE_CORTEX_RIGHT": 29_716,
    "CIFTI_STRUCTURE_ACCUMBENS_LEFT": 135,
    "CIFTI_STRUCTURE_ACCUMBENS_RIGHT": 140,
    "CIFTI_STRUCTURE_AMYGDALA_LEFT": 315,
    "CIFTI_STRUCTURE_AMYGDALA_RIGHT": 332,
    "CIFTI_STRUCTURE_BRAIN_STEM": 3_472,
    "CIFTI_STRUCTURE_CAUDATE_LEFT": 728,
    "CIFTI_STRUCTURE_CAUDATE_RIGHT": 755,
    "CIFTI_STRUCTURE_CEREBELLUM_LEFT": 8_709,
    "CIFTI_STRUCTURE_CEREBELLUM_RIGHT": 9_144,
    "CIFTI_STRUCTURE_DIENCEPHALON_VENTRAL_LEFT": 706,
    "CIFTI_STRUCTURE_DIENCEPHALON_VENTRAL_RIGHT": 712,
    "CIFTI_STRUCTURE_HIPPOCAMPUS_LEFT": 764,
    "CIFTI_STRUCTURE_HIPPOCAMPUS_RIGHT": 795,
    "CIFTI_STRUCTURE_PALLIDUM_LEFT": 297,
    "CIFTI_STRUCTURE_PALLIDUM_RIGHT": 260,
    "CIFTI_STRUCTURE_PUTAMEN_LEFT": 1_060,
    "CIFTI_STRUCTURE_PUTAMEN_RIGHT": 1_010,
    "CIFTI_STRUCTURE_THALAMUS_LEFT": 1_288,
    "CIFTI_STRUCTURE_THALAMUS_RIGHT": 1_248,
}
STANDARD_SURFACE_VERTICES = {
    "CIFTI_STRUCTURE_CORTEX_LEFT": 32_492,
    "CIFTI_STRUCTURE_CORTEX_RIGHT": 32_492,
}
STANDARD_VOLUME_SHAPE = (91, 109, 91)
STANDARD_VOLUME_AFFINE = np.array(
    [
        [-2.0, 0.0, 0.0, 90.0],
        [0.0, 2.0, 0.0, -126.0],
        [0.0, 0.0, 2.0, -72.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


@dataclass(frozen=True)
class SourceFile:
    """One immutable public input required by the atlas build."""

    url: str
    sha256: str


@dataclass(frozen=True)
class BuildContext:
    """Directories shared by the individual builders."""

    source_directory: Path
    staging_directory: Path

    def source(self, filename: str) -> Path:
        """Return one downloaded source path."""
        return self.source_directory / filename

    def output(self, subdirectory: str, filename: str) -> Path:
        """Return one staged output path, creating its directory."""
        directory = self.staging_directory / subdirectory
        directory.mkdir(parents=True, exist_ok=True)
        return directory / filename


# ============================================================================
# Pinned public sources
# ============================================================================
TIAN_COMMIT = "dcad93421ea8021d6c5738df0a915a2223cd82aa"
TIAN_COMBINED_BASE = (
    "https://raw.githubusercontent.com/yetianmed/subcortex/"
    f"{TIAN_COMMIT}/Group-Parcellation/3T/Cortex-Subcortex"
)


def _source(base: str, filename: str, sha256: str) -> SourceFile:
    """Create one pinned source-file definition."""
    return SourceFile(url=f"{base}/{filename}", sha256=sha256)


SOURCES = {
    "Schaefer2018_400Parcels_7Networks_order_Tian_Subcortex_S3.dlabel.nii": _source(
        TIAN_COMBINED_BASE,
        "Schaefer2018_400Parcels_7Networks_order_Tian_Subcortex_S3.dlabel.nii",
        "3ee6ea48cfcf0c800894a442a539bd4cea0f0f29de2efc363e24b1e448ffcafb",
    ),
}


# ============================================================================
# Sources
# ============================================================================
def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_checksum(path: Path, expected: str) -> None:
    """Raise if a file does not have its expected SHA-256 digest."""
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(
            f"Checksum mismatch for {path}. Expected {expected}, got {actual}."
        )


def download_source(source: SourceFile, destination: Path) -> None:
    """Download and verify one source file without exposing partial output."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        verify_checksum(destination, source.sha256)
        return

    temporary_path = destination.with_name(f".{destination.name}.download")
    request = urllib.request.Request(
        source.url,
        headers={"User-Agent": "the-oscillatory-brain-atlas-builder"},
    )

    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            with temporary_path.open("wb") as output_file:
                shutil.copyfileobj(response, output_file)
        verify_checksum(temporary_path, source.sha256)
        temporary_path.replace(destination)
    except Exception as error:
        temporary_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to download atlas source: {source.url}"
        ) from error


def download_sources(source_directory: Path) -> None:
    """Download and verify every input required by the build."""
    for filename, source in SOURCES.items():
        print(f"Source: {filename}")
        download_source(source, source_directory / filename)


# ============================================================================
# Atlases
# ============================================================================
def build_schaefer_tian(context: BuildContext) -> None:
    """Stage the Schaefer-400 and Tian-S3 atlas, published pre-built by Tian."""
    shutil.copyfile(
        context.source(
            "Schaefer2018_400Parcels_7Networks_order_"
            "Tian_Subcortex_S3.dlabel.nii"
        ),
        context.output(
            "schaefer_tian",
            "Schaefer7Networks-Tian_400parcels-S3_dense-fsLR32k.dlabel.nii",
        ),
    )


def build_all(context: BuildContext) -> None:
    """Run every builder."""
    build_schaefer_tian(context)


# ============================================================================
# Validation
# ============================================================================
def _atlas_coverage(
    labels: np.ndarray,
    brain_axis: cifti2.BrainModelAxis,
) -> str:
    """Determine which spatial components contain nonzero labels."""
    has_cortex = False
    has_subcortex = False
    for structure, index, _ in brain_axis.iter_structures():
        if not np.any(labels[index] != 0):
            continue
        if structure in CORTEX_STRUCTURES:
            has_cortex = True
        else:
            has_subcortex = True

    if has_cortex and has_subcortex:
        return "full-brain"
    if has_cortex:
        return "cortical"
    if has_subcortex:
        return "subcortical"
    raise ValueError("Atlas contains no labeled regions.")


def _validate_brain_axis(
    path: Path,
    brain_axis: cifti2.BrainModelAxis,
    mesh: str,
) -> None:
    """Validate that an atlas lies exactly on its declared grayordinate axis."""
    if mesh != "dense-fsLR32k":
        raise ValueError(f"Unknown atlas geometry {mesh!r}: {path}")

    structures = {
        structure: int(axis_part.size)
        for structure, _, axis_part in brain_axis.iter_structures()
    }
    valid = (
        brain_axis.size == 91_282
        and structures == STANDARD_STRUCTURE_SIZES
        and dict(brain_axis.nvertices) == STANDARD_SURFACE_VERTICES
        and brain_axis.volume_shape == STANDARD_VOLUME_SHAPE
        and brain_axis.affine is not None
        and np.array_equal(brain_axis.affine, STANDARD_VOLUME_AFFINE)
    )
    if not valid:
        raise ValueError(f"Atlas does not match the expected {mesh} axis: {path}")


def validate_atlas(
    path: Path,
    expected_rois: int,
    expected_coverage: str,
    expected_mesh: str,
) -> None:
    """Validate one CIFTI atlas against its inventory entry."""
    image = nib.load(str(path), mmap=False)
    if not isinstance(image, nib.Cifti2Image):
        raise ValueError(f"Not a CIFTI atlas: {path}")

    data = np.asarray(image.dataobj)
    if data.ndim != 2 or data.shape[0] != 1:
        raise ValueError(f"Atlas must contain exactly one label map: {path}")
    values = data[0]
    if not np.isfinite(values).all():
        raise ValueError(f"Atlas contains non-finite labels: {path}")
    if not np.equal(values, np.floor(values)).all():
        raise ValueError(f"Atlas contains non-integer labels: {path}")

    label_axis = image.header.get_axis(0)
    brain_axis = image.header.get_axis(1)
    if not isinstance(label_axis, cifti2.LabelAxis):
        raise ValueError(f"CIFTI row axis is not a label axis: {path}")
    if not isinstance(brain_axis, cifti2.BrainModelAxis):
        raise ValueError(f"CIFTI column axis is not a brain model: {path}")
    _validate_brain_axis(path, brain_axis, expected_mesh)

    names = {
        int(key): value[0]
        for key, value in label_axis.label[0].items()
        if key != 0
    }
    label_keys = {int(key) for key in np.unique(values) if key != 0}
    missing_names = label_keys.difference(names)
    if missing_names:
        raise ValueError(f"Atlas labels are missing names: {sorted(missing_names)}")
    if len(label_keys) != expected_rois:
        raise ValueError(
            f"Atlas contains {len(label_keys)} regions; expected "
            f"{expected_rois}: {path}"
        )

    coverage = _atlas_coverage(values, brain_axis)
    if coverage != expected_coverage:
        raise ValueError(
            f"Atlas coverage is {coverage!r}; expected "
            f"{expected_coverage!r}: {path}"
        )

    networks = {region_network(names[key]) for key in label_keys}
    if networks != set(NETWORKS):
        raise ValueError(
            f"Atlas regions do not cover exactly the networks {NETWORKS}: {path}"
        )


def validate_build(staging_directory: Path) -> None:
    """Validate every registered atlas."""
    inventory = load_inventory(INVENTORY_PATH)

    for row in inventory.itertuples(index=False):
        relative_directory = Path(row.path).relative_to(INVENTORY_ROOT)
        atlas_path = staging_directory / relative_directory / row.filename
        if not atlas_path.is_file():
            raise FileNotFoundError(f"Built atlas not found: {atlas_path}")
        validate_atlas(
            atlas_path,
            int(row.n_rois),
            row.coverage,
            row.mesh_or_volume,
        )


# ============================================================================
# Publication
# ============================================================================
def publish_build(staging_directory: Path, output_directory: Path) -> None:
    """Replace published files only after the complete build passes."""
    for source_path in sorted(staging_directory.rglob("*")):
        if not source_path.is_file():
            continue

        relative_path = source_path.relative_to(staging_directory)
        destination = output_directory / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = destination.with_name(f".{destination.name}.tmp")

        try:
            shutil.copyfile(source_path, temporary_path)
            temporary_path.replace(destination)
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise


# ============================================================================
# Command line
# ============================================================================
def _parse_arguments(
    arguments: list[str] | None = None,
) -> argparse.Namespace:
    """Parse atlas-builder command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Rebuild and validate the project atlas set."
    )
    parser.add_argument(
        "output_directory",
        nargs="?",
        type=Path,
        default=ATLAS_DIRECTORY,
        help="Destination root; defaults to the project atlas directory.",
    )
    parser.add_argument(
        "--source-directory",
        type=Path,
        default=DEFAULT_SOURCE_DIRECTORY,
        help="Verified source-file cache.",
    )
    return parser.parse_args(arguments)


def main(arguments: list[str] | None = None) -> int:
    """Run the reproducible atlas build."""
    options = _parse_arguments(arguments)
    output_directory = options.output_directory.resolve()
    source_directory = options.source_directory.resolve()

    print("Verifying source files...")
    download_sources(source_directory)

    with tempfile.TemporaryDirectory(prefix="atlas-build-") as temporary:
        staging_directory = Path(temporary)
        context = BuildContext(
            source_directory=source_directory,
            staging_directory=staging_directory,
        )

        print("Building...")
        build_all(context)
        print("Validating...")
        validate_build(staging_directory)
        print(f"Publishing to: {output_directory}")
        publish_build(staging_directory, output_directory)

    print("Done. All atlases were built and validated successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
