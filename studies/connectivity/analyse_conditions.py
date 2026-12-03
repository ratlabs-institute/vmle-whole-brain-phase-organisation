"""Paired rest-vs-movie comparison of q_d (fraction above surrogate
threshold), for each domain (region, timepoint) and measure (correlation,
fisher), across the 177 participants, with d_RM and its 95% CI (Appendix B
table).

Also gives the dataset-level numbers quoted in Appendix B: the lowest f_d of
any single dataset per domain and measure, as a multiple of the nominal 0.05
rate, and the mean f_d over all datasets.

Reads compute_connectivity.py's region_dataset_summary.csv and
timepoint_dataset_summary.csv (one row per dataset). Writes to results/:
    dataset_run_summary.csv            the fraction above threshold summarised per run
    participant_condition.csv          each participant's runs averaged within a condition,
                                       also read by figure_connectivity.py
    participant_condition_summary.csv  that table summarised per condition
    paired_condition_test.csv          the rest-vs-movie comparison
    dataset_extremes.csv               the lowest and mean f_d per domain and measure

Usage
-----
    python analyse_conditions.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from analysis.paired_comparison import paired_comparison

ATLAS = "Schaefer400"
DOMAINS = ["region", "timepoint"]
METHODS = ["correlation", "fisher"]
RESULTS_DIR = Path(__file__).with_name("results")
NOMINAL_RATE = 0.05


def false_discovery_rate(p_values: np.ndarray) -> np.ndarray:
    """Benjamini–Hochberg adjusted p values."""
    p_values = np.asarray(p_values, dtype=float)
    count = p_values.size
    order = np.argsort(p_values)
    ranked = p_values[order]
    adjusted_ranked = ranked * count / np.arange(1, count + 1)
    adjusted_ranked = np.minimum.accumulate(adjusted_ranked[::-1])[::-1]
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = np.minimum(adjusted_ranked, 1.0)
    return adjusted


def summary_tables() -> None:
    """Write run-level and participant-condition descriptive summaries."""
    tables = []
    for domain, filename in (
        ("region", "region_dataset_summary.csv"),
        ("timepoint", "timepoint_dataset_summary.csv"),
    ):
        tables.append(pd.read_csv(RESULTS_DIR / filename).assign(domain=domain))
    datasets = pd.concat(tables, ignore_index=True)

    grouped = datasets.groupby(
        ["domain", "atlas_label", "method", "condition", "run"], sort=False
    )
    run_summary = grouped.agg(
        fraction_mean=("fraction_above_threshold", "mean"),
        fraction_std=("fraction_above_threshold", "std"),
        fraction_median=("fraction_above_threshold", "median"),
        fraction_q25=("fraction_above_threshold", lambda values: values.quantile(0.25)),
        fraction_q75=("fraction_above_threshold", lambda values: values.quantile(0.75)),
        threshold_median=("threshold", "median"),
        threshold_q25=("threshold", lambda values: values.quantile(0.25)),
        threshold_q75=("threshold", lambda values: values.quantile(0.75)),
        mean_absolute_median=("mean_absolute", "median"),
        proportion_above_null=("fraction_above_threshold", lambda values: (values > 0.05).mean()),
        n=("fraction_above_threshold", "size"),
    ).reset_index()
    run_summary.to_csv(RESULTS_DIR / "dataset_run_summary.csv", index=False)

    participant_condition = (
        datasets.groupby(
            ["domain", "atlas_label", "method", "condition", "subject"],
            sort=False,
        )[["fraction_above_threshold", "threshold"]]
        .mean()
        .reset_index()
    )
    participant_condition.to_csv(RESULTS_DIR / "participant_condition.csv", index=False)
    condition_summary = (
        participant_condition.groupby(
            ["domain", "atlas_label", "method", "condition"], sort=False
        )
        .agg(
            fraction_mean=("fraction_above_threshold", "mean"),
            fraction_std=("fraction_above_threshold", "std"),
            fraction_median=("fraction_above_threshold", "median"),
            fraction_q05=("fraction_above_threshold", lambda values: values.quantile(0.05)),
            fraction_q25=("fraction_above_threshold", lambda values: values.quantile(0.25)),
            fraction_q75=("fraction_above_threshold", lambda values: values.quantile(0.75)),
            fraction_q95=("fraction_above_threshold", lambda values: values.quantile(0.95)),
            threshold_median=("threshold", "median"),
            threshold_q25=("threshold", lambda values: values.quantile(0.25)),
            threshold_q75=("threshold", lambda values: values.quantile(0.75)),
            proportion_above_null=("fraction_above_threshold", lambda values: (values > 0.05).mean()),
            n=("fraction_above_threshold", "size"),
        )
        .reset_index()
    )
    # fraction_q05/q95 are the whiskers of the boxes in connectivity_dataset_summary.pdf.
    condition_summary.to_csv(RESULTS_DIR / "participant_condition_summary.csv", index=False)


def main() -> None:
    summary_tables()
    table = pd.read_csv(RESULTS_DIR / "participant_condition.csv")
    table = table[table.atlas_label == ATLAS]

    rows = []
    for domain in DOMAINS:
        for method in METHODS:
            subset = table[(table.domain == domain) & (table.method == method)]
            wide = subset.pivot(index="subject", columns="condition", values="fraction_above_threshold")
            rest, movie = wide["rest"], wide["movie"]
            difference = rest - movie
            _, p_value = stats.wilcoxon(difference)
            effect = paired_comparison(rest.to_numpy(), movie.to_numpy())
            rows.append(
                {
                    "domain": domain,
                    "method": method,
                    "rest_mean": rest.mean(),
                    "rest_std": rest.std(),
                    "movie_mean": movie.mean(),
                    "movie_std": movie.std(),
                    "diff_mean": difference.mean(),
                    "diff_std": difference.std(),
                    "pct_rest_gt_movie": (difference > 0).mean() * 100,
                    "wilcoxon_p": p_value,
                    "d_rm": effect["cohens_d"],
                    "d_rm_ci_low": effect["d_ci_low"],
                    "d_rm_ci_high": effect["d_ci_high"],
                }
            )
    summary = pd.DataFrame(rows)
    summary["q_fdr"] = false_discovery_rate(summary["wilcoxon_p"].to_numpy())
    output = RESULTS_DIR / "paired_condition_test.csv"
    summary.to_csv(output, index=False)
    print(summary.to_string(index=False))
    print(f"Saved {output}")

    datasets = pd.concat(
        pd.read_csv(RESULTS_DIR / f"{domain}_dataset_summary.csv").assign(domain=domain) for domain in DOMAINS
    )
    datasets = datasets[datasets.atlas_label == ATLAS]
    by_measure = datasets.groupby(["domain", "method"])["fraction_above_threshold"]
    extremes = pd.DataFrame({"minimum": by_measure.min(), "mean": by_measure.mean()})
    extremes["minimum_over_nominal"] = extremes["minimum"] / NOMINAL_RATE
    output = RESULTS_DIR / "dataset_extremes.csv"
    extremes.to_csv(output)
    print("\nf_d over all datasets, both conditions:")
    print(extremes.to_string())
    print(datasets.groupby("domain")["fraction_above_threshold"].agg(["min", "mean"]).to_string())
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
