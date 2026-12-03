"""Does phase-encoding direction (AP vs PA) leave a systematic trace in the
Kuramoto order parameter's summary statistics?

HCP 7T alternates acquisition direction across repetitions in a fixed
pattern, identical for every participant: rest follows PA, AP, PA, AP
(R1-R4) and movie follows AP, PA, PA, AP (M1-M4). This pattern is
confounded with run number (PA is always R1/R3 or M2/M3, AP is always
R2/R4 or M1/M4), so direction cannot be separated from "which run" in
general; what can be tested is whether runs sharing a direction differ
systematically from runs of the other direction, within each condition.

For each participant and condition, the two PA runs are averaged and
compared with the two AP runs (two-sided Wilcoxon signed-rank test,
Benjamini-Hochberg corrected within each condition), for each of five
whole-brain summary statistics. Reads results/whole_brain_per_run.csv,
written by compute_order_parameter.py; writes results/phase_encoding_check.csv.
Supports the statement on phase-encoding direction in the Methods.

Usage
-----
    python check_phase_encoding.py
"""

from pathlib import Path

import pandas as pd
from scipy import stats

from analysis.paths import REPO

RADIUS = REPO / "studies" / "order_parameter" / "results" / "whole_brain_per_run.csv"
RESULTS_DIR = Path(__file__).with_name("results")

DIRECTION = {
    "R1": "PA", "R2": "AP", "R3": "PA", "R4": "AP",
    "M1": "AP", "M2": "PA", "M3": "PA", "M4": "AP",
}

STATISTICS = [
    "mean_radius", "radius_cv", "mean_frequency_hz", "frequency_cv", "direction_fraction",
]


def main() -> None:
    table = pd.read_csv(RADIUS)
    table = table[table.atlas_label == "Schaefer400"].copy()
    table["direction"] = table["run"].map(DIRECTION)

    per_direction = (
        table.groupby(["subject", "condition", "direction"])[STATISTICS]
        .mean()
        .reset_index()
    )
    wide = per_direction.pivot(index=["subject", "condition"], columns="direction", values=STATISTICS)
    wide.columns = [f"{stat}_{direction}" for stat, direction in wide.columns]
    wide = wide.reset_index()

    records = []
    for condition in ["rest", "movie"]:
        subset = wide[wide.condition == condition]
        print(f"\n--- {condition}: PA (n=2 runs/participant) vs AP (n=2 runs/participant), n={len(subset)} participants ---")
        for statistic in STATISTICS:
            pa = subset[f"{statistic}_PA"]
            ap = subset[f"{statistic}_AP"]
            _, p = stats.wilcoxon(pa, ap)
            direction_sign = (pa > ap).mean()
            print(f"{statistic:>20s}: PA-AP mean diff = {(pa - ap).mean():+.5f}, fraction PA>AP = {direction_sign:.2f}, p = {p:.3g}")
            records.append(
                {"condition": condition, "statistic": statistic, "mean_difference_pa_minus_ap": (pa - ap).mean(),
                 "fraction_pa_greater": direction_sign, "p_value": p}
            )

    summary = pd.DataFrame(records)
    summary["q_value"] = summary.groupby("condition")["p_value"].transform(
        lambda p: stats.false_discovery_control(p, method="bh")
    )
    print("\n--- Benjamini-Hochberg corrected within each condition ---")
    print(summary.to_string(index=False))

    summary.to_csv(RESULTS_DIR / "phase_encoding_check.csv", index=False)
    print(f"\nSaved {RESULTS_DIR / 'phase_encoding_check.csv'}")


if __name__ == "__main__":
    main()
