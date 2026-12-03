"""Extend the cohort vMLE sweep to kappa 0.01-2.00 and ten modes.

Keeps the completed eight-mode, kappa 0.10-1.00 sweep (compute_cohort_sweep.py) unchanged
and adds modes 9-10 over that interval and all ten modes over the new bandwidths, reusing
the uniform surrogates and representative-participant results of compute_example_sweep.py.
Writes one HDF5 file per participant (results/cohort_sweep_full/subjects/) with the
per-kappa supported order, plus a manifest, summary and progress file. Each dataset
checkpoints its circular-shift surrogates every five iterations, so the run can be
interrupted and resumed.

Usage
-----
    python compute_cohort_sweep_full.py [--workers N] [--subjects-per-run N] [--prepare-only] [--status]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import h5py
import numpy as np

from analysis.hcp_data import RUN_LABELS, find_runs, find_subjects, load
from analysis.narrowband import ANALYSIS_TIMEPOINTS, prepare_phase
from analysis.paths import REPO
from analysis.surrogates import random_shift
from analysis.vmle import laplacian_eigenvalues, phase_similarity, resolution_ratios

from design import ATLAS, CONFIDENCE, RESULTS, SEED, SUBJECT

HERE = Path(__file__).parent


RUNS = tuple(RUN_LABELS)
KAPPAS = np.round(np.arange(0.01, 2.001, 0.01), 2)
MAX_MODES = 10
N_EIGENVALUES = 2 * MAX_MODES + 1
N_SURROGATES = 100
MIN_VALID_SURROGATES = 95
CHECKPOINT_EVERY = 5

LEGACY = RESULTS / "cohort_sweep"
OUTPUT = RESULTS / "cohort_sweep_full"
SUBJECTS = OUTPUT / "subjects"
WORK = OUTPUT / "work"
REPRESENTATIVE = RESULTS / "example_sweep"
LEGACY_KAPPAS = np.round(np.arange(0.10, 1.001, 0.01), 2)
LEGACY_MODES = 8
MIDDLE = np.flatnonzero(np.isin(KAPPAS, LEGACY_KAPPAS))


def _configuration() -> dict:
    return {
        "algorithm_version": 1,
        "atlas": ATLAS,
        "analysis_timepoints": ANALYSIS_TIMEPOINTS,
        "maximum_modes": MAX_MODES,
        "surrogates": N_SURROGATES,
        "minimum_valid_surrogates": MIN_VALID_SURROGATES,
        "confidence": CONFIDENCE,
        "kappas": KAPPAS.tolist(),
        "seed": SEED,
        "legacy_source": str(LEGACY.relative_to(REPO)),
        "legacy_kappas": LEGACY_KAPPAS.tolist(),
        "legacy_modes": LEGACY_MODES,
    }


def _configuration_hash(configuration: dict) -> str:
    encoded = json.dumps(configuration, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _spectrum(similarity: np.ndarray) -> np.ndarray:
    values = np.empty((len(KAPPAS), N_EIGENVALUES))
    for index, kappa in enumerate(KAPPAS):
        values[index] = laplacian_eigenvalues(
            similarity,
            float(kappa),
            n_values=N_EIGENVALUES,
        )
    return values


def _diagnostics(eigenvalues: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ratios = np.vstack(
            [resolution_ratios(row)[:MAX_MODES] for row in eigenvalues]
        )
    pairs = eigenvalues[:, 1 : 2 * MAX_MODES : 2]
    return ratios, pairs


def _legacy_run(subject: str, run: str) -> dict[str, np.ndarray]:
    path = LEGACY / "subjects" / f"{subject}.h5"
    if not path.exists():
        raise RuntimeError(f"Missing legacy subject archive {path}.")
    with h5py.File(path, "r") as archive:
        if run not in archive or not bool(archive[run].attrs.get("complete", False)):
            raise RuntimeError(f"Incomplete legacy result for {subject} {run}.")
        group = archive[run]
        if not np.array_equal(group["kappas"][:], LEGACY_KAPPAS):
            raise RuntimeError(f"Unexpected legacy kappa grid for {subject} {run}.")
        return {
            "observed_ratios": group["observed_resolution_ratios"][:],
            "observed_pairs": group["observed_pair_eigenvalues"][:],
            "shift_pairs": group["shift_null_pair_eigenvalues"][:],
            "supported": group["supported"][:].astype(bool),
        }


def _merge_legacy(
    subject: str,
    run: str,
    observed_ratios: np.ndarray,
    observed_pairs: np.ndarray,
    shift_pairs: np.ndarray,
) -> np.ndarray:
    legacy = _legacy_run(subject, run)
    observed_ratios[np.ix_(MIDDLE, np.arange(LEGACY_MODES))] = legacy[
        "observed_ratios"
    ]
    observed_pairs[np.ix_(MIDDLE, np.arange(LEGACY_MODES))] = legacy[
        "observed_pairs"
    ]
    shift_pairs[MIDDLE, :, :LEGACY_MODES] = legacy["shift_pairs"]
    return legacy["supported"]


def _random_reference_path() -> Path:
    return OUTPUT / "random_phase_reference.npz"


def _prepare_random_reference() -> None:
    destination = _random_reference_path()
    if destination.exists():
        with np.load(destination, allow_pickle=False) as data:
            if (
                not np.array_equal(data["kappas"], KAPPAS)
                or data["resolution_ratios"].shape
                != (len(KAPPAS), N_SURROGATES, MAX_MODES)
            ):
                raise RuntimeError(f"Incompatible random reference {destination}.")
        return

    chunks = []
    for start in range(0, N_SURROGATES, 5):
        stop = min(start + 5, N_SURROGATES)
        path = REPRESENTATIVE / "checkpoints" / f"random_{start:03d}_{stop - 1:03d}.npz"
        if not path.exists():
            raise RuntimeError(
                "The shared full-grid random reference is unavailable. Run "
                "compute_example_sweep.py once before the cohort extension."
            )
        with np.load(path, allow_pickle=False) as data:
            chunks.append(data["ratios"])
    ratios = np.concatenate(chunks, axis=1)
    if ratios.shape != (len(KAPPAS), N_SURROGATES, MAX_MODES):
        raise RuntimeError(f"Unexpected assembled random-null shape {ratios.shape}.")

    legacy_path = LEGACY / "random_phase_reference.npz"
    with np.load(legacy_path, allow_pickle=False) as data:
        if not np.array_equal(data["kappas"], LEGACY_KAPPAS):
            raise RuntimeError("Unexpected legacy random-reference grid.")
        ratios[MIDDLE, :, :LEGACY_MODES] = data["resolution_ratios"]

    temporary = destination.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        kappas=KAPPAS,
        resolution_ratios=ratios,
        source="merged legacy and extended representative references",
    )
    temporary.replace(destination)


def _random_ratios() -> np.ndarray:
    with np.load(_random_reference_path(), allow_pickle=False) as data:
        return data["resolution_ratios"]


def _work_path(subject: str, run: str) -> Path:
    return WORK / f"{subject}_{run}.npz"


def _load_work(subject: str, run: str) -> tuple[int, np.ndarray]:
    path = _work_path(subject, run)
    if not path.exists():
        return 0, np.full(
            (len(KAPPAS), N_SURROGATES, MAX_MODES),
            np.nan,
            dtype=float,
        )
    with np.load(path, allow_pickle=False) as data:
        completed = int(data["completed_surrogates"])
        values = data["shift_pair_eigenvalues"]
    expected = (len(KAPPAS), N_SURROGATES, MAX_MODES)
    if values.shape != expected or not 0 <= completed <= N_SURROGATES:
        raise RuntimeError(f"Invalid work checkpoint {path}.")
    return completed, values


def _save_work(
    subject: str,
    run: str,
    completed: int,
    values: np.ndarray,
) -> None:
    destination = _work_path(subject, run)
    temporary = destination.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        completed_surrogates=completed,
        shift_pair_eigenvalues=values,
    )
    temporary.replace(destination)


def _shift_pairs(
    phases: np.ndarray,
    subject: str,
    run: str,
) -> np.ndarray:
    completed, values = _load_work(subject, run)
    if completed:
        print(
            f"[{subject} {run}] resuming at surrogate {completed + 1}/"
            f"{N_SURROGATES}",
            flush=True,
        )
    started = time.perf_counter()
    run_index = RUNS.index(run) + 1
    for surrogate in range(completed, N_SURROGATES):
        rng = np.random.default_rng(
            np.random.SeedSequence(
                [SEED, 20261011, int(subject), run_index, surrogate]
            )
        )
        shifted = random_shift(phases, rng)
        _, values[:, surrogate] = _diagnostics(
            _spectrum(phase_similarity(shifted))
        )
        finished = surrogate + 1
        if finished % CHECKPOINT_EVERY == 0 or finished == N_SURROGATES:
            _save_work(subject, run, finished, values)
            elapsed = time.perf_counter() - started
            processed = finished - completed
            remaining = (
                elapsed / processed * (N_SURROGATES - finished)
                if processed
                else 0.0
            )
            print(
                f"[{subject} {run}] surrogate {finished}/{N_SURROGATES} "
                f"({elapsed / 60:.1f} min this session, "
                f"{remaining / 60:.1f} min remaining)",
                flush=True,
            )
    return values


def _evaluate(
    observed_ratios: np.ndarray,
    observed_pairs: np.ndarray,
    shift_pairs: np.ndarray,
    random_ratios: np.ndarray,
) -> dict[str, np.ndarray | int | float | bool]:
    random_counts = np.isfinite(random_ratios).sum(axis=1)
    shift_counts = np.isfinite(shift_pairs).sum(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        random_thresholds = np.nanquantile(
            random_ratios,
            CONFIDENCE,
            axis=1,
        )
        shift_thresholds = np.nanquantile(
            shift_pairs,
            1.0 - CONFIDENCE,
            axis=1,
        )
    valid = (
        (random_counts >= MIN_VALID_SURROGATES)
        & (shift_counts >= MIN_VALID_SURROGATES)
        & np.isfinite(random_thresholds)
        & np.isfinite(shift_thresholds)
    )
    resolved = valid & (observed_ratios > random_thresholds)
    organised = valid & (observed_pairs < shift_thresholds)
    supported = resolved & organised
    counts = supported.sum(axis=1).astype(int)
    order = np.cumprod(supported, axis=1).sum(axis=1).astype(int)
    maximum = int(counts.max())
    locations = np.flatnonzero(counts == maximum)
    return {
        "random_resolution_thresholds": random_thresholds,
        "shift_eigenvalue_thresholds": shift_thresholds,
        "random_valid_surrogates": random_counts,
        "shift_valid_surrogates": shift_counts,
        "null_valid": valid,
        "pair_resolved": resolved,
        "organised": organised,
        "supported": supported,
        "supported_pair_counts": counts,
        "supported_order": order,
        "maximum_supported_pair_count": maximum,
        "first_kappa_at_maximum": float(KAPPAS[locations[0]]),
        "kappa_points_at_maximum": int(len(locations)),
        "reaches_mode_cap": bool(maximum == MAX_MODES),
    }


def _write_dataset(
    subject: str,
    run: str,
    observed_ratios: np.ndarray,
    observed_pairs: np.ndarray,
    shift_pairs: np.ndarray,
    legacy_supported: np.ndarray,
    configuration_hash: str,
    source: str,
) -> None:
    random_ratios = _random_ratios()
    result = _evaluate(
        observed_ratios,
        observed_pairs,
        shift_pairs,
        random_ratios,
    )
    if not np.array_equal(
        result["supported"][MIDDLE, :LEGACY_MODES],
        legacy_supported,
    ):
        raise RuntimeError(
            f"Legacy support decisions changed during merge for {subject} {run}."
        )

    path = SUBJECTS / f"{subject}.h5"
    with h5py.File(path, "a") as archive:
        existing_hash = archive.attrs.get("configuration_hash")
        if existing_hash is not None and existing_hash != configuration_hash:
            raise RuntimeError(f"Configuration mismatch in {path}.")
        archive.attrs["subject"] = subject
        archive.attrs["configuration_hash"] = configuration_hash
        if run in archive:
            del archive[run]
        group = archive.create_group(run)
        arrays = {
            "kappas": KAPPAS,
            "observed_resolution_ratios": observed_ratios,
            "observed_pair_eigenvalues": observed_pairs,
            "shift_null_pair_eigenvalues": shift_pairs,
            **{
                name: value
                for name, value in result.items()
                if isinstance(value, np.ndarray)
            },
        }
        for name, values in arrays.items():
            group.create_dataset(
                name,
                data=values,
                compression="gzip",
                compression_opts=4,
                shuffle=True,
            )
        for name, value in result.items():
            if not isinstance(value, np.ndarray):
                group.attrs[name] = value
        group.attrs["source"] = source
        group.attrs["legacy_support_preserved"] = True
        group.attrs["complete"] = True
        archive.flush()

    work = _work_path(subject, run)
    if work.exists():
        work.unlink()


def _run_complete(subject: str, run: str) -> bool:
    path = SUBJECTS / f"{subject}.h5"
    if not path.exists():
        return False
    with h5py.File(path, "r") as archive:
        return bool(run in archive and archive[run].attrs.get("complete", False))


def _run_one(
    subject: str,
    run: str,
    configuration_hash: str,
) -> None:
    if _run_complete(subject, run):
        return
    print(f"[{subject} {run}] starting", flush=True)
    run_paths = dict(find_runs(subject))
    phases = prepare_phase(load(run_paths[run], ATLAS))
    if phases.shape != (ANALYSIS_TIMEPOINTS, 450):
        raise RuntimeError(f"Unexpected phase shape {phases.shape} for {subject} {run}.")
    observed_ratios, observed_pairs = _diagnostics(
        _spectrum(phase_similarity(phases))
    )
    shift_pairs = _shift_pairs(phases, subject, run)
    legacy_supported = _merge_legacy(
        subject,
        run,
        observed_ratios,
        observed_pairs,
        shift_pairs,
    )
    _write_dataset(
        subject,
        run,
        observed_ratios,
        observed_pairs,
        shift_pairs,
        legacy_supported,
        configuration_hash,
        "computed full-grid extension merged with legacy middle block",
    )
    print(f"[{subject} {run}] complete", flush=True)


def _subject_worker(
    subject: str,
    configuration_hash: str,
) -> tuple[str, int, float]:
    started = time.perf_counter()
    completed = 0
    for run in RUNS:
        _run_one(subject, run, configuration_hash)
        if _run_complete(subject, run):
            completed += 1
    return subject, completed, time.perf_counter() - started


def _import_representative(configuration_hash: str) -> int:
    imported = 0
    for run in ("R1", "M1"):
        if _run_complete(SUBJECT, run):
            continue
        path = REPRESENTATIVE / f"{run}_diagnostics.npz"
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as data:
            if not np.array_equal(data["kappas"], KAPPAS):
                raise RuntimeError(f"Unexpected representative grid in {path}.")
            observed_ratios = data["observed_ratios"].copy()
            observed_pairs = data["observed_pair_eigenvalues"].copy()
            shift_pairs = data["shift_pair_eigenvalues"].copy()
        legacy_supported = _merge_legacy(
            SUBJECT,
            run,
            observed_ratios,
            observed_pairs,
            shift_pairs,
        )
        _write_dataset(
            SUBJECT,
            run,
            observed_ratios,
            observed_pairs,
            shift_pairs,
            legacy_supported,
            configuration_hash,
            "imported extended representative sweep merged with legacy middle block",
        )
        imported += 1
        print(f"[{SUBJECT} {run}] imported from representative sweep", flush=True)
    return imported


def _counts(subjects: list[str]) -> tuple[int, int, int]:
    datasets = sum(_run_complete(subject, run) for subject in subjects for run in RUNS)
    complete_subjects = sum(
        all(_run_complete(subject, run) for run in RUNS)
        for subject in subjects
    )
    return datasets, len(subjects) * len(RUNS), complete_subjects


def _write_summary(subjects: list[str]) -> None:
    rows = []
    for subject in subjects:
        path = SUBJECTS / f"{subject}.h5"
        if not path.exists():
            continue
        with h5py.File(path, "r") as archive:
            for run in RUNS:
                if run not in archive or not bool(
                    archive[run].attrs.get("complete", False)
                ):
                    continue
                group = archive[run]
                rows.append(
                    {
                        "subject": subject,
                        "run": run,
                        "condition": "rest" if run.startswith("R") else "movie",
                        "maximum_supported_pair_count": int(
                            group.attrs["maximum_supported_pair_count"]
                        ),
                        "first_kappa_at_maximum": float(
                            group.attrs["first_kappa_at_maximum"]
                        ),
                        "kappa_points_at_maximum": int(
                            group.attrs["kappa_points_at_maximum"]
                        ),
                        "reaches_mode_cap": bool(group.attrs["reaches_mode_cap"]),
                    }
                )
    destination = OUTPUT / "group_summary.csv"
    temporary = destination.with_suffix(".tmp.csv")
    fieldnames = list(rows[0]) if rows else ["subject", "run"]
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(destination)


def _write_progress(subjects: list[str], latest: str | None = None) -> None:
    datasets, total, complete_subjects = _counts(subjects)
    destination = OUTPUT / "progress.json"
    temporary = destination.with_suffix(".tmp.json")
    temporary.write_text(
        json.dumps(
            {
                "datasets_complete": datasets,
                "datasets_total": total,
                "fraction_complete": datasets / total,
                "subjects_complete": complete_subjects,
                "subjects_total": len(subjects),
                "latest_subject": latest,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    temporary.replace(destination)


def _prepare() -> tuple[list[str], str]:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    SUBJECTS.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    subjects = find_subjects()
    if len(subjects) != 177:
        raise RuntimeError(f"Expected 177 participants, found {len(subjects)}.")
    configuration = _configuration()
    configuration_hash = _configuration_hash(configuration)
    manifest = OUTPUT / "manifest.json"
    if manifest.exists():
        existing = json.loads(manifest.read_text(encoding="utf-8"))
        if existing["configuration_hash"] != configuration_hash:
            raise RuntimeError(f"Configuration mismatch in {manifest}.")
    else:
        manifest.write_text(
            json.dumps(
                {
                    "analysis": "full-range group vMLE null sweep",
                    "configuration_hash": configuration_hash,
                    "merge_policy": (
                        "retain the completed first eight modes over kappa "
                        "0.10--1.00 exactly; add modes 9--10 there and all ten "
                        "modes over the newly added bandwidths"
                    ),
                    **configuration,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    _prepare_random_reference()
    _import_representative(configuration_hash)
    _write_summary(subjects)
    _write_progress(subjects)
    return subjects, configuration_hash


def main(workers: int, subjects_per_run: int, prepare_only: bool, status: bool) -> None:
    subjects, configuration_hash = _prepare()
    datasets, total, complete_subjects = _counts(subjects)
    print(
        f"Current progress: {datasets}/{total} datasets, "
        f"{complete_subjects}/{len(subjects)} complete participants",
        flush=True,
    )
    if prepare_only or status:
        return

    pending = [
        subject
        for subject in subjects
        if not all(_run_complete(subject, run) for run in RUNS)
    ]
    if subjects_per_run:
        pending = pending[:subjects_per_run]
    if not pending:
        print("The full-range cohort sweep is complete.", flush=True)
        return

    print(
        f"Starting {len(pending)} pending participants with {workers} workers. "
        "Completed datasets and five-surrogate work checkpoints will be reused.",
        flush=True,
    )
    executor = ProcessPoolExecutor(max_workers=workers)
    futures = {
        executor.submit(_subject_worker, subject, configuration_hash): subject
        for subject in pending
    }
    try:
        for index, future in enumerate(as_completed(futures), start=1):
            subject, completed_runs, elapsed = future.result()
            print(
                f"[GLOBAL] {index}/{len(pending)} scheduled participants finished; "
                f"latest {subject} ({completed_runs}/8 runs, "
                f"{elapsed / 3600:.2f} h)",
                flush=True,
            )
            _write_summary(subjects)
            _write_progress(subjects, subject)
    except KeyboardInterrupt:
        print(
            "Interruption requested. Cancelling work not yet started. "
            "Completed five-surrogate checkpoints can be resumed.",
            flush=True,
        )
        for future in futures:
            future.cancel()
        executor.shutdown(wait=False, cancel_futures=True)
        _write_summary(subjects)
        _write_progress(subjects)
        return
    else:
        executor.shutdown(wait=True)
    _write_summary(subjects)
    _write_progress(subjects)
    datasets, total, complete_subjects = _counts(subjects)
    print(
        f"Progress after this run: {datasets}/{total} datasets, "
        f"{complete_subjects}/{len(subjects)} complete participants",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument(
        "--subjects-per-run",
        type=int,
        default=0,
        help="process only this many pending participants; zero processes all",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="assemble shared inputs and import completed representative results",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="report current progress without starting participant work",
    )
    arguments = parser.parse_args()
    if arguments.workers < 1:
        parser.error("--workers must be positive")
    if arguments.subjects_per_run < 0:
        parser.error("--subjects-per-run cannot be negative")
    main(
        arguments.workers,
        arguments.subjects_per_run,
        arguments.prepare_only,
        arguments.status,
    )
