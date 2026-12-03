"""Coupling regimes of the two second-order modes, by mean-frequency ratio.

The coupling between the two modes depends on the mode-2-to-mode-1 mean-frequency ratio
(figure_second_order_mode_coupling.py). This script computes the regime summary reported
in the Results:

1. Bin the per-dataset ratio (width BIN_WIDTH) and take the mean radius
   correlation per bin (bins with at least MIN_BIN_COUNT datasets); the ratio
   at which this binned mean crosses zero, by linear interpolation between
   bin centres, separates the two regimes.
2. Mean radius correlation and phase-locking below the crossing and near a
   ratio of 2 (within NEAR_TWO of 2).
3. Number of datasets beyond the crossing, per condition.
4. Within datasets below the crossing, the rest-versus-movie comparison of
   both coupling measures (qualifying runs averaged per participant and
   condition, paired test as elsewhere), repeated for a range of fixed
   cutoffs as a robustness check.

Reads the per-dataset table through figure_second_order_mode_coupling.load_dataset(), prints
the results, and writes binned_radius_correlation.csv, regimes.csv,
beyond_crossing_counts.csv and near_one_condition_comparison.csv to
results/second_order_regimes/.

Usage
-----
    python analyse_second_order_regimes.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import figure_second_order_mode_coupling as summary  # data loading and paired test

RESULTS = Path(__file__).parent / "results" / "second_order_regimes"
BIN_WIDTH = 0.1
MIN_BIN_COUNT = 10
NEAR_TWO = 0.15
ROBUSTNESS_CUTOFFS = [1.2, 1.3, 1.4, 1.5]
MEASURES = ["radius_correlation_mean", "phase_locking_mean"]


def zero_crossing(data: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    edges = np.arange(np.floor(data.frequency_ratio.min() * 10) / 10, data.frequency_ratio.max() + BIN_WIDTH, BIN_WIDTH)
    binned = data.assign(bin=pd.cut(data.frequency_ratio, edges)).groupby("bin", observed=True)
    table = binned.agg(n=("radius_correlation_mean", "size"), radius=("radius_correlation_mean", "mean"),
                       locking=("phase_locking_mean", "mean")).reset_index()
    table["centre"] = [interval.mid for interval in table["bin"]]
    table = table[table.n >= MIN_BIN_COUNT].reset_index(drop=True)
    for i in range(len(table) - 1):
        a, b = table.loc[i], table.loc[i + 1]
        if a.radius < 0 <= b.radius:
            return float(a.centre + (0 - a.radius) * (b.centre - a.centre) / (b.radius - a.radius)), table
    raise RuntimeError("Binned radius correlation never crosses zero.")


def near_one_comparison(data: pd.DataFrame, cutoff: float) -> list[dict]:
    below = data[data.frequency_ratio < cutoff]
    per_subject = below.groupby(["subject", "condition"])[MEASURES].mean().reset_index()
    rows = []
    for measure in MEASURES:
        wide = per_subject.pivot(index="subject", columns="condition", values=measure).dropna()
        result = summary.paired_comparison(wide["rest"].to_numpy(), wide["movie"].to_numpy())
        rows.append({"cutoff": cutoff, "measure": measure, "n_participants": len(wide),
                     "rest_mean": wide["rest"].mean(), "movie_mean": wide["movie"].mean(), **result})
    return rows


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    data = summary.load_dataset()

    crossing, bins = zero_crossing(data)
    bins.drop(columns="bin").to_csv(RESULTS / "binned_radius_correlation.csv", index=False)

    below = data[data.frequency_ratio < crossing]
    near_two = data[(data.frequency_ratio - 2).abs() <= NEAR_TWO]
    beyond = data[data.frequency_ratio >= crossing]
    regimes = pd.DataFrame([
        {"regime": "below crossing", "n": len(below), **below[MEASURES].mean().to_dict()},
        {"regime": f"within {NEAR_TWO} of 2", "n": len(near_two), **near_two[MEASURES].mean().to_dict()},
    ])
    regimes.to_csv(RESULTS / "regimes.csv", index=False)
    counts = beyond.condition.value_counts().reindex(["rest", "movie"]).rename("beyond_crossing")
    counts.to_csv(RESULTS / "beyond_crossing_counts.csv")

    comparisons = [row for cutoff in [crossing, *ROBUSTNESS_CUTOFFS] for row in near_one_comparison(data, cutoff)]
    pd.DataFrame(comparisons).to_csv(RESULTS / "near_one_condition_comparison.csv", index=False)

    print(f"zero crossing of binned radius correlation: ratio {crossing:.3f}")
    print(regimes.round(3).to_string(index=False))
    print(f"beyond crossing: {counts.to_dict()} of {len(data)} ({len(beyond) / len(data):.1%})")
    print(pd.DataFrame(comparisons).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
