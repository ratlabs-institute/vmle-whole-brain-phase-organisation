"""Paired rest-versus-movie comparison for all seven order-parameter summary
statistics, at the network level (7 Yeo networks + subcortex), extending the
four primary metrics already in network_comparisons_low.csv.

Also reproduces the parts of Appendix C not stored elsewhere:
- d_RM and its 95% CI for every row of the rest-versus-movie table, global and
  network;
- the global row's q, Benjamini-Hochberg corrected across its own four
  statistics (mean radius, radius s.d., mean frequency, frequency s.d.);
- the direction-fraction table: mean +/- s.d. per condition and the lowest
  value in any single dataset, globally and per network.

Reads the per-run and per-participant tables written by compute_order_parameter.py
(whole_brain_* and network_*_low). Writes results/network_comparisons_low_full.csv,
whole_brain_comparisons_family.csv and direction_fraction_summary.csv.

Usage
-----
    python analyse_conditions.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from analysis.paired_comparison import paired_comparison

from compute_order_parameter import false_discovery_rate, paired_comparisons

RESULTS = Path(__file__).with_name("results")
METRICS = [
    "mean_radius",
    "std_radius",
    "radius_cv",
    "mean_frequency_hz",
    "std_frequency_hz",
    "frequency_cv",
    "direction_fraction",
]
GLOBAL_FAMILY = ["mean_radius", "std_radius", "mean_frequency_hz", "std_frequency_hz"]


def add_effect_sizes(comparisons: pd.DataFrame, per_subject: pd.DataFrame, grouping: list[str]) -> pd.DataFrame:
    """Append d_RM and its 95% CI to each row of a paired_comparisons table."""
    rows = []
    for _, row in comparisons.iterrows():
        subset = per_subject
        for column in grouping:
            subset = subset[subset[column] == row[column]]
        wide = subset.pivot(index="subject", columns="condition", values=row["metric"]).dropna()
        effect = paired_comparison(wide["rest"].to_numpy(), wide["movie"].to_numpy())
        rows.append({"d_rm": effect["cohens_d"], "d_rm_ci_low": effect["d_ci_low"], "d_rm_ci_high": effect["d_ci_high"]})
    return pd.concat([comparisons.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def main() -> None:
    network_subject = pd.read_csv(RESULTS / "network_per_subject_low.csv", dtype={"subject": str})
    comparisons = paired_comparisons(network_subject, ["atlas_label", "network"], METRICS)
    comparisons = add_effect_sizes(comparisons, network_subject, ["atlas_label", "network"])
    output = RESULTS / "network_comparisons_low_full.csv"
    comparisons.to_csv(output, index=False)
    print(f"Saved {output.relative_to(RESULTS.parents[2])}")

    whole_subject = pd.read_csv(RESULTS / "whole_brain_per_subject.csv", dtype={"subject": str})
    whole = paired_comparisons(whole_subject, ["atlas_label"], GLOBAL_FAMILY)
    whole = add_effect_sizes(whole, whole_subject, ["atlas_label"])
    whole["q_family"] = false_discovery_rate(whole["p_raw"].to_numpy())
    output = RESULTS / "whole_brain_comparisons_family.csv"
    whole.to_csv(output, index=False)
    print("\nGlobal order parameter, BH-corrected across its four statistics:")
    print(whole[["metric", "mean_difference", "std_difference", "p_raw", "q_family", "d_rm", "d_rm_ci_low", "d_rm_ci_high"]].to_string(index=False))
    print("\nNetworks, BH-corrected across the 8 networks per statistic:")
    shown = comparisons[comparisons.metric.isin(GLOBAL_FAMILY)].sort_values(["metric", "network"])
    print(shown[["metric", "network", "p_fdr", "d_rm", "d_rm_ci_low", "d_rm_ci_high"]].to_string(index=False))
    print(f"Saved {output.relative_to(RESULTS.parents[2])}")

    whole_run = pd.read_csv(RESULTS / "whole_brain_per_run.csv").assign(network="Global")
    network_run = pd.read_csv(RESULTS / "network_per_run_low.csv")
    per_subject = pd.concat([whole_subject.assign(network="Global"), network_subject])
    direction = per_subject.pivot_table(
        index="network", columns="condition", values="direction_fraction", aggfunc=["mean", "std"]
    )
    direction.columns = [f"{condition}_{statistic}" for statistic, condition in direction.columns]
    direction["dataset_minimum"] = pd.concat([whole_run, network_run]).groupby("network")["direction_fraction"].min()
    output = RESULTS / "direction_fraction_summary.csv"
    direction.to_csv(output)
    print("\nDirection fraction: mean, s.d. across participants, and lowest single dataset:")
    print(direction.to_string(float_format="{:.4f}".format))
    print(f"Saved {output.relative_to(RESULTS.parents[2])}")


if __name__ == "__main__":
    main()
