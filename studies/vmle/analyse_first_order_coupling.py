"""Coupling of the first-order mode with the order parameter, globally and per network.

For each participant, condition (rest, movie) and category (global or one of the 8
networks), averages over runs the first-order mode's radius correlation and phase-locking
with the whole-brain order parameter (global) or with each network's own order parameter.
figure_first_order_networks.py imports this module for these per-participant values and for
the shared network order, names and colours.

Reads results/first_order_coupling/dataset_network_coupling.csv (compute_first_order_coupling.py)
and results/first_order_cohort/run_comparison.csv (compute_first_order_cohort.py). Writes the
mean and between-participant s.d. per category and condition to
results/first_order_coupling_summary/summary.csv.

Usage
-----
    python analyse_first_order_coupling.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from analysis.viz.style import LIGHT_GREY, MEAN_COLOR

HERE = Path(__file__).parent

NETWORK_COUPLING = HERE / "results" / "first_order_coupling" / "dataset_network_coupling.csv"
WHOLE_BRAIN_COUPLING = HERE / "results" / "first_order_cohort" / "run_comparison.csv"
RESULTS = HERE / "results" / "first_order_coupling_summary"

NETWORK_ORDER = [
    "SomMot",
    "SalVentAttn",
    "DorsAttn",
    "Vis",
    "Default",
    "Limbic",
    "Cont",
    "Subcortex",
]
NETWORK_FULL_NAME = {
    "Cont": "Control",
    "Default": "Default Mode",
    "DorsAttn": "Dorsal Attention",
    "Limbic": "Limbic",
    "SalVentAttn": "Salience/Ventral Attention",
    "SomMot": "Somatomotor",
    "Subcortex": "Subcortex",
    "Vis": "Visual",
}
CONDITIONS = ["rest", "movie"]
CONDITION_LABELS = {"rest": "Rest", "movie": "Movie"}
MEASURES = [("radius_correlation_mean", "Radius correlation"), ("phase_locking_mean", "Phase-locking")]
WHOLE_BRAIN_COLOUR = LIGHT_GREY
MEDIAN_COLOUR = "black"
MEAN_COLOUR = MEAN_COLOR


def per_subject_condition_means() -> pd.DataFrame:
    """One row per (subject, condition, category), category being 'Global' or one of the 8
    networks, with each participant's runs within a condition averaged."""
    network = pd.read_csv(NETWORK_COUPLING)
    network = network[network.network.isin(NETWORK_ORDER)]
    network_means = (
        network.groupby(["subject", "condition", "network"], as_index=False)[
            ["radius_correlation_mean", "phase_locking_mean"]
        ]
        .mean()
        .rename(columns={"network": "category"})
    )
    network_means["category"] = network_means["category"].map(NETWORK_FULL_NAME)

    whole_brain = pd.read_csv(WHOLE_BRAIN_COUPLING)
    whole_brain["condition"] = whole_brain.run.str[0].map({"R": "rest", "M": "movie"})
    whole_brain_means = (
        whole_brain.groupby(["subject", "condition"], as_index=False)[
            ["radius_correlation_mean", "phase_locking_1_1_mean"]
        ]
        .mean()
        .rename(columns={"phase_locking_1_1_mean": "phase_locking_mean"})
    )
    whole_brain_means["category"] = "Global"

    return pd.concat([whole_brain_means, network_means], ignore_index=True)


def summarise(per_subject: pd.DataFrame) -> pd.DataFrame:
    """Mean and between-participant s.d. per (category, condition, measure)."""
    summary = per_subject.groupby(["category", "condition"], as_index=False)[
        ["radius_correlation_mean", "phase_locking_mean"]
    ].agg(["mean", "std"])
    summary.columns = ["category", "condition"] + [
        f"{measure}_{statistic}" for measure, statistic in summary.columns[2:]
    ]
    return summary


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    per_subject = per_subject_condition_means()

    summary = summarise(per_subject)
    output = RESULTS / "summary.csv"
    summary.to_csv(output, index=False)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
