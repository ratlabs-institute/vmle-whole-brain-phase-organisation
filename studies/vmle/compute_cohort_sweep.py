"""Resumable vMLE bandwidth sweep of the whole cohort, kappa 0.10-1.00, eight modes.

For every participant and run, computes the observed resolution ratios and pair eigenvalues
over the kappa grid with both null references: a shared uniform (random-phase) reference
and 100 dataset-specific circular-shift surrogates. Writes one HDF5 file per participant,
with progress.json and group_summary.csv, to results/cohort_sweep/. Raw surrogates,
affinity matrices and eigenvectors are not kept. compute_cohort_sweep_full.py extends
this sweep to kappa 0.01-2.00 and ten modes.

Usage
-----
    python compute_cohort_sweep.py [--workers N] [--quick-test]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import h5py
import numpy as np

from analysis.hcp_data import RUN_LABELS, find_runs, find_subjects, load
from analysis.narrowband import ANALYSIS_TIMEPOINTS, prepare_phase
from analysis.surrogates import random_shift
from analysis.vmle import laplacian_eigenvalues, phase_similarity, resolution_ratios
from analysis.vmle_selection import NullReference, random_phase_reference

from design import ATLAS, CONFIDENCE, RESULTS, SEED

STUDY = Path(__file__).parent


MAX_MODES = 8
N_EIGENVALUES = 2 * MAX_MODES + 1
KAPPAS = np.round(np.arange(0.10, 1.001, 0.01), 2)
N_SURROGATES = 100
RUNS = tuple(RUN_LABELS)
OUTPUT = RESULTS / "cohort_sweep"
RANDOM_REGIONS = 450


def _configuration(surrogates: int, kappas: np.ndarray) -> dict:
    return {
        "algorithm_version": 4,
        "atlas": ATLAS,
        "analysis_timepoints": ANALYSIS_TIMEPOINTS,
        "maximum_modes": MAX_MODES,
        "surrogates": surrogates,
        "confidence": CONFIDENCE,
        "kappas": kappas.tolist(),
        "seed": SEED,
    }


def _configuration_hash(configuration: dict) -> str:
    encoded = json.dumps(configuration, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _spectrum(similarity: np.ndarray, kappas: np.ndarray) -> np.ndarray:
    values = np.empty((len(kappas), N_EIGENVALUES))
    for index, kappa in enumerate(kappas):
        values[index] = laplacian_eigenvalues(
            similarity, float(kappa), n_values=N_EIGENVALUES
        )
    return values


def _diagnostics(eigenvalues: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ratios = np.vstack([resolution_ratios(row)[:MAX_MODES] for row in eigenvalues])
    pair_eigenvalues = eigenvalues[:, 1 : 2 * MAX_MODES : 2]
    return ratios, pair_eigenvalues


def _random_ratio_thresholds(
    reference: NullReference, kappas: np.ndarray
) -> np.ndarray:
    indices = []
    for kappa in kappas:
        matches = np.flatnonzero(np.isclose(reference.kappas, kappa))
        if matches.size != 1:
            raise RuntimeError(f"Random reference has no unique kappa={kappa:.2f}.")
        indices.append(int(matches[0]))
    return np.quantile(
        reference.resolution_ratios[indices, :, :MAX_MODES],
        CONFIDENCE,
        axis=1,
    )


def _support(
    observed_ratios: np.ndarray,
    observed_pairs: np.ndarray,
    random_thresholds: np.ndarray,
    shift_pairs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    shift_thresholds = np.quantile(shift_pairs, 1.0 - CONFIDENCE, axis=1)
    resolved = observed_ratios > random_thresholds
    organised = observed_pairs < shift_thresholds
    return resolved, organised, resolved & organised, shift_thresholds


def _seed(subject: str, run: str) -> np.random.Generator:
    return np.random.default_rng(
        np.random.SeedSequence([SEED, int(subject), RUNS.index(run) + 1])
    )


def _shift_spectra(
    phases: np.ndarray,
    kappas: np.ndarray,
    surrogates: int,
    subject: str,
    run: str,
    stage: str,
) -> np.ndarray:
    pair_values = np.empty((len(kappas), surrogates, MAX_MODES))
    rng = _seed(subject, run)
    started = time.perf_counter()
    report_every = max(1, surrogates // 10)
    for surrogate in range(surrogates):
        shifted = random_shift(phases, rng)
        eigenvalues = _spectrum(phase_similarity(shifted), kappas)
        _, pair_values[:, surrogate] = _diagnostics(eigenvalues)
        completed = surrogate + 1
        if completed == 1 or completed == surrogates or completed % report_every == 0:
            elapsed = time.perf_counter() - started
            remaining = elapsed / completed * (surrogates - completed)
            print(
                f"[{subject} {run}] {stage} {completed}/{surrogates} "
                f"({elapsed / 60:.1f} min elapsed, "
                f"{remaining / 60:.1f} min remaining)",
                flush=True,
            )
    return pair_values


def _write_dataset(group: h5py.Group, name: str, values: np.ndarray) -> None:
    group.create_dataset(
        name,
        data=values,
        compression="gzip",
        compression_opts=4,
        shuffle=True,
    )


def _run_one(
    phases: np.ndarray,
    subject: str,
    run: str,
    random_reference: NullReference,
    kappas: np.ndarray,
    surrogates: int,
) -> dict[str, np.ndarray | float | int | bool]:
    observed = _spectrum(phase_similarity(phases), kappas)
    shifted = _shift_spectra(
        phases, kappas, surrogates, subject, run, "sweep"
    )
    ratios, pairs = _diagnostics(observed)
    random_thresholds = _random_ratio_thresholds(random_reference, kappas)
    resolved, organised, supported, shift_thresholds = _support(
        ratios, pairs, random_thresholds, shifted
    )
    counts = supported.sum(axis=1).astype(int)
    maximum = int(counts.max())
    maximum_indices = np.flatnonzero(counts == maximum)
    return {
        "kappas": kappas,
        "observed_eigenvalues": observed,
        "observed_resolution_ratios": ratios,
        "observed_pair_eigenvalues": pairs,
        "shift_null_pair_eigenvalues": shifted,
        "random_resolution_thresholds": random_thresholds,
        "shift_eigenvalue_thresholds": shift_thresholds,
        "pair_resolved": resolved,
        "organised": organised,
        "supported": supported,
        "supported_pair_counts": counts,
        "maximum_supported_pair_count": maximum,
        "first_kappa_at_maximum": float(kappas[maximum_indices[0]]),
        "kappa_points_at_maximum": int(maximum_indices.size),
        "reaches_mode_cap": bool(maximum == MAX_MODES),
    }


def _subject_worker(
    subject: str,
    runs: tuple[str, ...],
    output: str,
    configuration: dict,
    configuration_hash: str,
) -> tuple[str, int, float]:
    started = time.perf_counter()
    output_path = Path(output)
    subject_path = output_path / "subjects" / f"{subject}.h5"
    random_reference = NullReference.load(output_path / "random_phase_reference.npz")
    kappas = np.asarray(configuration["kappas"], dtype=float)
    surrogates = int(configuration["surrogates"])
    run_paths = dict(find_runs(subject))
    completed = 0

    subject_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(subject_path, "a") as archive:
        existing_hash = archive.attrs.get("configuration_hash")
        if existing_hash is not None and existing_hash != configuration_hash:
            raise RuntimeError(f"Configuration mismatch in {subject_path}.")
        archive.attrs["subject"] = subject
        archive.attrs["configuration_hash"] = configuration_hash
        archive.attrs["configuration"] = json.dumps(configuration, sort_keys=True)

    for run in runs:
        with h5py.File(subject_path, "a") as archive:
            if run in archive and bool(archive[run].attrs.get("complete", False)):
                print(f"[{subject} {run}] already complete; skipping", flush=True)
                completed += 1
                continue
            if run in archive:
                del archive[run]

        print(f"[{subject} {run}] starting", flush=True)
        phases = prepare_phase(load(run_paths[run], ATLAS))
        result = _run_one(
            phases,
            subject,
            run,
            random_reference,
            kappas,
            surrogates,
        )
        with h5py.File(subject_path, "a") as archive:
            group = archive.create_group(run)
            for name, values in result.items():
                if isinstance(values, np.ndarray):
                    _write_dataset(group, name, values)
                else:
                    group.attrs[name] = values
            group.attrs["complete"] = True
            archive.flush()
        completed += 1
        print(
            f"[{subject} {run}] complete; "
            f"maximum {result['maximum_supported_pair_count']}/{MAX_MODES} "
            f"across the fixed kappa grid "
            f"[{completed}/{len(runs)} runs]",
            flush=True,
        )
    return subject, completed, time.perf_counter() - started


def _prepare_output(output: Path, configuration: dict, quick_test: bool) -> str:
    output.mkdir(parents=True, exist_ok=True)
    (output / "subjects").mkdir(exist_ok=True)
    configuration_hash = _configuration_hash(configuration)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing["configuration_hash"] != configuration_hash:
            raise RuntimeError(
                f"Existing output has a different configuration: {manifest_path}"
            )
    else:
        manifest_path.write_text(
            json.dumps(
                {
                    "analysis": "fixed-grid group vMLE null sweep",
                    "quick_test": quick_test,
                    "configuration_hash": configuration_hash,
                    **configuration,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    destination = output / "random_phase_reference.npz"
    if destination.exists():
        reference = NullReference.load(destination)
        compatible = bool(
            reference.kind == "random_phase"
            and reference.timepoints == ANALYSIS_TIMEPOINTS
            and reference.regions == RANDOM_REGIONS
            and reference.max_modes == MAX_MODES
            and reference.n_surrogates == int(configuration["surrogates"])
            and np.array_equal(
                reference.kappas, np.asarray(configuration["kappas"], dtype=float)
            )
        )
        if not compatible:
            raise RuntimeError(f"Incompatible random-phase reference: {destination}")
    else:
        print(
            f"Building shared random-phase reference "
            f"({configuration['surrogates']} surrogates)",
            flush=True,
        )
        started = time.perf_counter()

        def report(completed: int, total: int) -> None:
            report_every = max(1, total // 10)
            if completed == 1 or completed == total or completed % report_every == 0:
                elapsed = time.perf_counter() - started
                remaining = elapsed / completed * (total - completed)
                print(
                    f"[RANDOM NULL] {completed}/{total} "
                    f"({elapsed / 60:.1f} min elapsed, "
                    f"{remaining / 60:.1f} min remaining)",
                    flush=True,
                )

        reference = random_phase_reference(
            ANALYSIS_TIMEPOINTS,
            RANDOM_REGIONS,
            np.asarray(configuration["kappas"], dtype=float),
            MAX_MODES,
            int(configuration["surrogates"]),
            np.random.default_rng(np.random.SeedSequence([SEED, 0, MAX_MODES])),
            report,
        )
        reference.save(destination)
    return configuration_hash


def _write_progress(
    output: Path,
    finished: int,
    total: int,
    elapsed: float,
    remaining: float,
    latest_subject: str | None,
) -> None:
    destination = output / "progress.json"
    temporary = output / "progress.json.tmp"
    temporary.write_text(
        json.dumps(
            {
                "subjects_complete": finished,
                "subjects_total": total,
                "fraction_complete": finished / total if total else 1.0,
                "elapsed_hours": elapsed / 3600,
                "estimated_remaining_hours": remaining / 3600,
                "latest_subject": latest_subject,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    temporary.replace(destination)


def _write_summary(output: Path, subjects: list[str], runs: tuple[str, ...]) -> None:
    rows = []
    for subject in subjects:
        path = output / "subjects" / f"{subject}.h5"
        if not path.exists():
            continue
        with h5py.File(path, "r") as archive:
            for run in runs:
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
                        "maximum_supported_pair_count": group.attrs[
                            "maximum_supported_pair_count"
                        ],
                        "first_kappa_at_maximum": group.attrs[
                            "first_kappa_at_maximum"
                        ],
                        "kappa_points_at_maximum": group.attrs[
                            "kappa_points_at_maximum"
                        ],
                        "reaches_mode_cap": group.attrs["reaches_mode_cap"],
                    }
                )
    destination = output / "group_summary.csv"
    temporary = output / "group_summary.csv.tmp"
    fieldnames = list(rows[0]) if rows else ["subject", "run"]
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(destination)


def main(workers: int, quick_test: bool) -> None:
    if quick_test:
        subjects = find_subjects()[:1]
        runs = ("R1",)
        surrogates = 2
        kappas = np.array([0.10, 0.11, 0.12, 0.13])
        output = RESULTS / "cohort_sweep_quick_test"
    else:
        subjects = find_subjects()
        runs = RUNS
        surrogates = N_SURROGATES
        kappas = KAPPAS
        output = OUTPUT

    configuration = _configuration(surrogates, kappas)
    configuration_hash = _prepare_output(output, configuration, quick_test)
    print(
        f"Starting {len(subjects)} subjects, {len(runs)} runs each, "
        f"{surrogates} surrogates, {workers} workers. Output: {output}",
        flush=True,
    )
    started = time.perf_counter()
    finished = 0
    _write_progress(output, 0, len(subjects), 0.0, 0.0, None)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _subject_worker,
                subject,
                runs,
                str(output),
                configuration,
                configuration_hash,
            ): subject
            for subject in subjects
        }
        for future in as_completed(futures):
            subject, completed_runs, subject_seconds = future.result()
            finished += 1
            elapsed = time.perf_counter() - started
            remaining = elapsed / finished * (len(subjects) - finished)
            print(
                f"[GLOBAL] {finished}/{len(subjects)} subjects complete; "
                f"latest {subject} ({completed_runs} runs, "
                f"{subject_seconds / 60:.1f} min); estimated remaining "
                f"{remaining / 3600:.1f} h",
                flush=True,
            )
            _write_progress(
                output,
                finished,
                len(subjects),
                elapsed,
                remaining,
                subject,
            )
            _write_summary(output, subjects, runs)
    _write_summary(output, subjects, runs)
    print(
        f"[GLOBAL] complete in {(time.perf_counter() - started) / 3600:.2f} h",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument(
        "--quick-test",
        action="store_true",
        help="run two surrogates for the first participant's R1, in a separate output folder",
    )
    arguments = parser.parse_args()
    if arguments.workers < 1:
        parser.error("--workers must be positive")
    main(arguments.workers, arguments.quick_test)
