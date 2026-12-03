"""Kuramoto order parameter, whole brain and per network, for every participant and run (Appendix C).

For each of the 177 participants and each of the eight runs, the narrowband regional phases
are reduced to the whole-brain order parameter z(t) = R(t) exp(i psi(t)), and to one such
trajectory per network (the 7 Yeo networks and the subcortex). Each trajectory is summarised
by trajectory_summary() (mean radius, radius s.d. and CV, mean frequency, frequency s.d. and
CV, direction fraction, dominant frequency). The runs of each participant are then averaged
within condition, summarised across participants, and compared between rest and movie
(paired Wilcoxon signed-rank test, Benjamini-Hochberg corrected across networks).

Writes to results/:
    whole_brain_per_run.csv, whole_brain_per_subject.csv       per run, and per participant and condition
    whole_brain_run_summary.csv, whole_brain_condition_summary.csv
    whole_brain_comparisons.csv                                rest versus movie
    network_*_low.csv                                          the same tables per network
    network_region_counts_low.csv                              regions per network
    analysis_manifest.json                                     participants, runs and preprocessing settings

The "_low" suffix is kept from the result file names; it denotes the 7-network grouping.

Usage
-----
    python compute_order_parameter.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from analysis.hcp_data import (
    ATLASES,
    DT,
    RUN_LABELS,
    RUN_TO_CONDITION,
    atlas_label,
    find_runs,
    find_subjects,
    load,
)
from analysis.narrowband import (
    ANALYSIS_TIMEPOINTS,
    FILTER_ORDER,
    HIGH,
    LOW,
    prepare_phase,
)
from analysis.networks import full_brain_groups, region_names
from analysis.trajectory import trajectory_summary

METRICS = [
    "mean_radius",
    "std_radius",
    "radius_cv",
    "mean_frequency_hz",
    "std_frequency_hz",
    "frequency_cv",
    "direction_fraction",
    "dominant_frequency_hz",
]
PRIMARY_METRICS = ["mean_radius", "radius_cv", "mean_frequency_hz", "frequency_cv"]

RESULTS = Path(__file__).with_name("results")


def characterize_resultant(resultant: np.ndarray) -> dict[str, float]:
    """Summarise one complex order parameter trajectory."""
    summary = trajectory_summary(resultant, DT)
    return {metric: summary[metric] for metric in METRICS}


def false_discovery_rate(p_values: np.ndarray) -> np.ndarray:
    """Benjamini–Hochberg adjusted p values."""
    p_values = np.asarray(p_values, dtype=float)
    if p_values.ndim != 1 or np.any(~np.isfinite(p_values)):
        raise ValueError("p values must be a finite one-dimensional array.")
    count = p_values.size
    order = np.argsort(p_values)
    ranked = p_values[order]
    adjusted_ranked = ranked * count / np.arange(1, count + 1)
    adjusted_ranked = np.minimum.accumulate(adjusted_ranked[::-1])[::-1]
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = np.minimum(adjusted_ranked, 1.0)
    return adjusted


def condition_table(per_run: pd.DataFrame, grouping: list[str]) -> pd.DataFrame:
    """Average four runs within participant and condition."""
    return (
        per_run.groupby(["subject", "condition", *grouping], sort=False)[METRICS]
        .mean()
        .reset_index()
    )


def descriptive_summary(table: pd.DataFrame, grouping: list[str]) -> pd.DataFrame:
    """Across-participant summaries for every order parameter quantity."""
    summary = (
        table.groupby(grouping, sort=False)[METRICS]
        .agg(["mean", "std", "median", lambda values: values.quantile(0.25), lambda values: values.quantile(0.75)])
        .rename(columns={"<lambda_0>": "q25", "<lambda_1>": "q75"}, level=1)
        .reset_index()
    )
    summary.columns = [
        first if second == "" else f"{first}_{second}"
        for first, second in summary.columns
    ]
    return summary


def paired_comparisons(
    per_subject: pd.DataFrame,
    grouping: list[str],
    metrics: list[str],
) -> pd.DataFrame:
    """Paired rest-minus-movie estimates and tests."""
    rows: list[dict] = []
    group_key = grouping[0] if len(grouping) == 1 else grouping
    for keys, group in per_subject.groupby(group_key, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        wide = group.pivot(index="subject", columns="condition", values=metrics)
        for metric in metrics:
            paired = wide[metric].dropna(subset=["rest", "movie"])
            rest = paired["rest"].to_numpy()
            movie = paired["movie"].to_numpy()
            difference = rest - movie
            if np.allclose(difference, 0):
                p_value = 1.0
            else:
                p_value = float(wilcoxon(difference, alternative="two-sided").pvalue)
            row = dict(zip(grouping, keys))
            row.update(
                {
                    "metric": metric,
                    "n": difference.size,
                    "rest_mean": rest.mean(),
                    "rest_std": rest.std(ddof=1),
                    "movie_mean": movie.mean(),
                    "movie_std": movie.std(ddof=1),
                    "mean_difference": difference.mean(),
                    "std_difference": difference.std(ddof=1),
                    "fraction_positive": np.mean(difference > 0),
                    "p_raw": p_value,
                }
            )
            rows.append(row)

    output = pd.DataFrame(rows)
    for _, indices in output.groupby("metric", sort=False).groups.items():
        output.loc[indices, "p_fdr"] = false_discovery_rate(
            output.loc[indices, "p_raw"].to_numpy()
        )
    return output


RESOLUTIONS = ["low"]  # the 7 Yeo networks and one subcortex group


def run() -> None:
    RESULTS.mkdir(exist_ok=True)
    subjects = find_subjects()
    if len(subjects) != 177:
        raise RuntimeError(f"Expected 177 complete participants, found {len(subjects)}.")

    functional_atlas = next(atlas for atlas in ATLASES if atlas.startswith("Schaefer"))
    functional_names = region_names(functional_atlas, subjects)
    group_labels = {
        resolution: full_brain_groups(functional_names, resolution)
        for resolution in RESOLUTIONS
    }
    group_masks = {
        resolution: {
            group: labels == group for group in sorted(set(labels))
        }
        for resolution, labels in group_labels.items()
    }
    for resolution, masks in group_masks.items():
        counts = pd.DataFrame(
            {"network": list(masks), "n_regions": [int(mask.sum()) for mask in masks.values()]}
        )
        counts.to_csv(RESULTS / f"network_region_counts_{resolution}.csv", index=False)

    whole_rows: list[dict] = []
    network_rows: dict[str, list[dict]] = {resolution: [] for resolution in RESOLUTIONS}

    print(
        f"order parameter rerun for {len(subjects)} participants, {len(RUN_LABELS)} runs, "
        f"{len(ATLASES)} atlases and {len(group_masks['low'])} whole-brain network groups."
    )

    for subject_index, subject in enumerate(subjects, start=1):
        subject_whole: list[dict] = []
        subject_network: dict[str, list[dict]] = {resolution: [] for resolution in RESOLUTIONS}
        runs = dict(find_runs(subject))
        for run_label in RUN_LABELS:
            condition = RUN_TO_CONDITION[run_label]
            path = runs[run_label]
            for atlas in ATLASES:
                label = atlas_label(atlas)
                phase = prepare_phase(load(path, atlas))
                unit = np.exp(1j * phase)
                resultant = unit.mean(axis=1)
                subject_whole.append(
                    {
                        "subject": subject,
                        "condition": condition,
                        "run": run_label,
                        "atlas_label": label,
                        "n_regions": phase.shape[1],
                        "n_timepoints": phase.shape[0],
                        **characterize_resultant(resultant),
                    }
                )

                if atlas == functional_atlas:
                    for resolution, masks in group_masks.items():
                        for network, mask in masks.items():
                            network_resultant = unit[:, mask].mean(axis=1)
                            subject_network[resolution].append(
                                {
                                    "subject": subject,
                                    "condition": condition,
                                    "run": run_label,
                                    "atlas_label": label,
                                    "network": network,
                                    "n_regions": int(mask.sum()),
                                    "n_timepoints": phase.shape[0],
                                    **characterize_resultant(network_resultant),
                                }
                            )

        whole_rows.extend(subject_whole)
        for resolution in RESOLUTIONS:
            network_rows[resolution].extend(subject_network[resolution])
        if subject_index % 10 == 0 or subject_index == len(subjects):
            print(f"  {subject_index}/{len(subjects)} participants complete", flush=True)

    whole_run = pd.DataFrame(whole_rows)
    whole_run.to_csv(RESULTS / "whole_brain_per_run.csv", index=False)
    whole_subject = condition_table(whole_run, ["atlas_label"])
    whole_subject.to_csv(RESULTS / "whole_brain_per_subject.csv", index=False)
    whole_run_summary = descriptive_summary(whole_run, ["atlas_label", "condition", "run"])
    whole_condition_summary = descriptive_summary(whole_subject, ["atlas_label", "condition"])
    whole_run_summary.to_csv(RESULTS / "whole_brain_run_summary.csv", index=False)
    whole_condition_summary.to_csv(RESULTS / "whole_brain_condition_summary.csv", index=False)
    whole_comparisons = paired_comparisons(whole_subject, ["atlas_label"], METRICS)
    whole_comparisons.to_csv(RESULTS / "whole_brain_comparisons.csv", index=False)

    for resolution in RESOLUTIONS:
        network_run = pd.DataFrame(network_rows[resolution])
        network_run.to_csv(RESULTS / f"network_per_run_{resolution}.csv", index=False)

        network_subject = condition_table(network_run, ["atlas_label", "network"])
        network_subject.to_csv(RESULTS / f"network_per_subject_{resolution}.csv", index=False)

        network_run_summary = descriptive_summary(
            network_run, ["atlas_label", "network", "condition", "run"]
        )
        network_condition_summary = descriptive_summary(
            network_subject, ["atlas_label", "network", "condition"]
        )
        network_run_summary.to_csv(RESULTS / f"network_run_summary_{resolution}.csv", index=False)
        network_condition_summary.to_csv(
            RESULTS / f"network_condition_summary_{resolution}.csv", index=False
        )

        network_comparisons = paired_comparisons(
            network_subject, ["atlas_label", "network"], PRIMARY_METRICS
        )
        network_comparisons.to_csv(RESULTS / f"network_comparisons_{resolution}.csv", index=False)

    manifest = {
        "participants": len(subjects),
        "runs": RUN_LABELS,
        "atlases": [atlas_label(atlas) for atlas in ATLASES],
        "networks_low": list(group_masks["low"]),
        "preprocessing": {
            "dt_seconds": DT,
            "band_hz": [LOW, HIGH],
            "filter_order": FILTER_ORDER,
            "filter_direction": "forward-backward",
            "analysis_timepoints": ANALYSIS_TIMEPOINTS,
        },
        "order_parameter_surrogate_model": False,
    }
    (RESULTS / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("order parameter numerical analysis complete.")


if __name__ == "__main__":
    run()
