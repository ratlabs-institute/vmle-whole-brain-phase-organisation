"""Coupling regimes of the two second-order modes, by mean-frequency ratio.

The coupling between the two modes depends on the mode-2-to-mode-1 mean-frequency ratio
(figure_second_order_mode_coupling.py). This script computes the regime summary reported
in the Results:

1. The ratio at which the mean radius correlation, binned in steps of 0.1, crosses
   zero (figure_second_order_mode_coupling.regime_crossing) separates the two regimes.
2. Mean radius correlation and phase-locking below the crossing and near a
   ratio of 2 (within NEAR_TWO of 2).
3. Number of datasets beyond the crossing, per condition.
4. Within datasets below the crossing, the rest-versus-movie comparison of
   both coupling measures (qualifying runs averaged per participant and
   condition, paired test as elsewhere), repeated for a range of fixed
   cutoffs as a robustness check.
5. Within datasets below the crossing only, the rest-versus-movie comparison of each network's
   and the global order parameter's combined coupling with each mode, as in
   analyse_conditions.py (Benjamini-Hochberg corrected across the 9 targets per mode), to
   check that the second-order condition effects are not driven by the harmonic datasets,
   which are mostly at rest.
6. Within datasets below the crossing only, the rest-versus-movie comparison of each mode's
   trajectory summary statistics, as in analyse_conditions.py (Benjamini-Hochberg corrected
   within each mode's 5 statistics), for the same check on Table vmle-second-order-paired.

Reads the per-dataset table through figure_second_order_mode_coupling.load_dataset(), prints
the results, and writes regimes.csv, beyond_crossing_counts.csv and
near_one_condition_comparison.csv, alternating_network_comparison.csv and
alternating_statistics_comparison.csv to results/second_order_regimes/.

Usage
-----
    python analyse_second_order_regimes.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from statsmodels.stats.multitest import multipletests

import combined_coupling as cc
import figure_second_order_mode_coupling as summary  # data loading, regime crossing and paired test

HERE = Path(__file__).parent
RESULTS = HERE / "results" / "second_order_regimes"
NEAR_TWO = 0.15
ROBUSTNESS_CUTOFFS = [1.2, 1.3, 1.4, 1.5]
MEASURES = ["radius_correlation_mean", "phase_locking_mean"]
STATISTICS = ["mean_radius", "std_radius", "mean_frequency_hz", "std_frequency_hz", "direction_fraction"]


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


def alternating_network_comparison(data: pd.DataFrame, crossing: float) -> pd.DataFrame:
    """Rest versus movie of each target's combined coupling with each mode, in the datasets
    below the crossing only."""
    coupling = HERE / "results" / "second_order_coupling"
    networks = cc.read_network_coupling(coupling / "mode_network_dataset.csv", 2)
    whole = cc.add_coupling(pd.read_csv(coupling / "mode_order_parameter_dataset.csv"), "Global", 2).assign(network="Global")
    table = pd.concat([networks, whole])
    table["subject"] = table["subject"].astype(str)
    keep = data.loc[data.frequency_ratio < crossing, ["subject", "run"]].astype(str)
    table = table.merge(keep, on=["subject", "run"])
    per_subject = table.groupby(["mode", "network", "subject", "condition"])[cc.COUPLING].mean().reset_index()
    rows = []
    for (mode, network), group in per_subject.groupby(["mode", "network"]):
        wide = group.pivot(index="subject", columns="condition", values=cc.COUPLING).dropna()
        result = summary.paired_comparison(wide["rest"].to_numpy(), wide["movie"].to_numpy())
        rows.append({"mode": mode, "network": network, "n_participants": len(wide),
                     "rest_mean": wide["rest"].mean(), "movie_mean": wide["movie"].mean(), **result})
    result = pd.DataFrame(rows)
    result["q"] = result.groupby("mode")["p"].transform(lambda p: multipletests(p, method="fdr_bh")[1])
    return result


def alternating_statistics_comparison(data: pd.DataFrame, crossing: float) -> pd.DataFrame:
    """Rest versus movie of each mode's trajectory summary statistics, in the datasets below
    the crossing only."""
    table = pd.read_csv(HERE / "results" / "second_order_cohort" / "dataset_metrics.csv", dtype={"subject": str})
    table = table.rename(columns={f"mode_{statistic}": statistic for statistic in STATISTICS})
    keep = data.loc[data.frequency_ratio < crossing, ["subject", "run"]].astype(str)
    table = table.merge(keep, on=["subject", "run"])
    per_subject = table.groupby(["mode", "subject", "condition"])[STATISTICS].mean().reset_index()
    rows = []
    for mode, group in per_subject.groupby("mode"):
        for statistic in STATISTICS:
            wide = group.pivot(index="subject", columns="condition", values=statistic).dropna()
            result = summary.paired_comparison(wide["rest"].to_numpy(), wide["movie"].to_numpy())
            rows.append({"mode": mode, "statistic": statistic, "n_participants": len(wide),
                         "rest_mean": wide["rest"].mean(), "movie_mean": wide["movie"].mean(), **result})
    result = pd.DataFrame(rows)
    result["q"] = result.groupby("mode")["p"].transform(lambda p: multipletests(p, method="fdr_bh")[1])
    return result


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    data = summary.load_dataset()

    crossing = summary.regime_crossing(data)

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

    alternating = alternating_network_comparison(data, crossing)
    alternating.to_csv(RESULTS / "alternating_network_comparison.csv", index=False)
    print("\nRest versus movie coupling with each mode, datasets below the crossing only:")
    columns = ["mode", "network", "n_participants", "rest_mean", "movie_mean", "cohens_d", "q"]
    print(alternating[columns].round(3).to_string(index=False))

    statistics = alternating_statistics_comparison(data, crossing)
    statistics.to_csv(RESULTS / "alternating_statistics_comparison.csv", index=False)
    print("\nRest versus movie trajectory statistics of each mode, datasets below the crossing only:")
    columns = ["mode", "statistic", "n_participants", "rest_mean", "movie_mean", "cohens_d", "d_ci_low", "d_ci_high", "q"]
    print(statistics[columns].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
