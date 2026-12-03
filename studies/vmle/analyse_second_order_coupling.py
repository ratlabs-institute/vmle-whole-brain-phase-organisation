"""Coupling of the two second-order modes with the order parameter, globally and per network.

For each participant, condition (rest, movie), mode (1, 2) and category (global or one of
the 8 networks), averages over runs the mode's radius correlation and phase-locking with
the whole-brain order parameter (global) or with each network's own order parameter.
figure_second_order_networks.py imports this module for these per-participant values and
for the shared network order, names and colours.

Reads results/second_order_coupling/mode_network_dataset.csv and
mode_order_parameter_dataset.csv, written by compute_second_order_coupling.py. Writes the
mean and between-participant s.d. per category, condition and mode to
results/second_order_coupling_summary/summary.csv.

Usage
-----
    python analyse_second_order_coupling.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from analysis.viz.style import LIGHT_GREY, MEAN_COLOR

HERE = Path(__file__).parent

NETWORK_COUPLING = HERE / "results" / "second_order_coupling" / "mode_network_dataset.csv"
WHOLE_BRAIN_COUPLING = HERE / "results" / "second_order_coupling" / "mode_order_parameter_dataset.csv"
RESULTS = HERE / "results" / "second_order_coupling_summary"

MODES = (1, 2)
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
    """One row per (subject, condition, mode, category), category being 'Global' or one of the 8
    networks, with each participant's runs within a condition averaged."""
    network = pd.read_csv(NETWORK_COUPLING)
    network = network[network.network.isin(NETWORK_ORDER)]
    network_means = (
        network.groupby(["subject", "condition", "mode", "network"], as_index=False)[
            ["radius_correlation_mean", "phase_locking_mean"]
        ]
        .mean()
        .rename(columns={"network": "category"})
    )
    network_means["category"] = network_means["category"].map(NETWORK_FULL_NAME)

    whole_brain = pd.read_csv(WHOLE_BRAIN_COUPLING)
    whole_brain_means = whole_brain.groupby(["subject", "condition", "mode"], as_index=False)[
        ["radius_correlation_mean", "phase_locking_mean"]
    ].mean()
    whole_brain_means["category"] = "Global"

    return pd.concat([whole_brain_means, network_means], ignore_index=True)


def summarise(per_subject: pd.DataFrame) -> pd.DataFrame:
    """Mean and between-participant s.d. per (category, condition, mode, measure)."""
    summary = per_subject.groupby(["category", "condition", "mode"], as_index=False)[
        ["radius_correlation_mean", "phase_locking_mean"]
    ].agg(["mean", "std"])
    summary.columns = ["category", "condition", "mode"] + [
        f"{measure}_{statistic}" for measure, statistic in summary.columns[3:]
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
