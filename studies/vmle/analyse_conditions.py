"""Rest-versus-movie comparisons of the first- and second-order representations.

Reproduces the q and d_z [95% CI] columns, and the lowest direction fraction
in any dataset, of these tables:
- first-order trajectory statistics (Table vmle-first-order-paired), BH across
  the 5 statistics;
- second-order trajectory statistics (Table vmle-second-order-paired), BH within
  each mode's 5 statistics;
- first-order coupling with the global and network order parameters (Table
  vmle-first-order-network), BH across the 8 networks per measure, global row
  unadjusted;
- second-order coupling (Table vmle-second-order-network), BH across the 8
  networks per mode and measure, global row unadjusted.

The coupling tables cover the combined coupling (combined_coupling.py) and its two
components, radius correlation and phase-locking, each its own correction family.

Each participant's runs are averaged within condition first, then compared with
analysis.paired_comparison (Wilcoxon signed-rank p, d_z and its t-based CI).

Reads first_order_cohort/dataset_metrics.csv, first_order_coupling/
subject_condition_coupling.csv, second_order_cohort/dataset_metrics.csv, and
second_order_coupling/mode_order_parameter_dataset.csv and
mode_network_dataset.csv; writes one CSV per table to
results/condition_comparisons/.

Usage
-----
    python analyse_conditions.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from statsmodels.stats.multitest import multipletests

from analysis.paired_comparison import paired_comparison

import combined_coupling as cc

RESULTS = Path(__file__).parent / "results"
OUTPUT = RESULTS / "condition_comparisons"
STATISTICS = ["mean_radius", "std_radius", "mean_frequency_hz", "std_frequency_hz", "direction_fraction"]
COUPLING = cc.MEASURES


def compare(per_subject: pd.DataFrame, groups: list[str], metrics: list[str], family: list[str]) -> pd.DataFrame:
    """Paired rest-vs-movie comparison per group and metric, BH corrected within each family."""
    rows = []
    for keys, group in per_subject.groupby(groups) if groups else [((), per_subject)]:
        for metric in metrics:
            wide = group.pivot(index="subject", columns="condition", values=metric).dropna()
            difference = wide["rest"] - wide["movie"]
            rows.append({
                **dict(zip(groups, keys)), "metric": metric, "n": len(wide),
                "rest_mean": wide["rest"].mean(), "rest_std": wide["rest"].std(),
                "movie_mean": wide["movie"].mean(), "movie_std": wide["movie"].std(),
                "difference_std": difference.std(), "fraction_rest_greater": (difference > 0).mean(),
                **paired_comparison(wide["rest"].to_numpy(), wide["movie"].to_numpy()),
            })
    table = pd.DataFrame(rows)
    by_family = table.groupby(family) if family else [(None, table)]
    for _, members in by_family:
        table.loc[members.index, "q"] = multipletests(members["p"], method="fdr_bh")[1]
    return table


def coupling_table(global_subject: pd.DataFrame, network_subject: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    """Global row with its unadjusted p, networks BH corrected per measure (and mode)."""
    whole = compare(global_subject, groups, COUPLING, groups + ["metric"]).assign(network="Global")
    whole["q"] = whole["p"]
    networks = compare(network_subject, groups + ["network"], COUPLING, groups + ["metric"])
    return pd.concat([whole, networks], ignore_index=True)


def report(name: str, table: pd.DataFrame) -> None:
    OUTPUT.mkdir(exist_ok=True)
    table.to_csv(OUTPUT / f"{name}.csv", index=False)
    keys = [column for column in ("mode", "network") if column in table]
    columns = keys + ["metric", "rest_mean", "movie_mean", "mean_difference", "q", "cohens_d", "d_ci_low", "d_ci_high"]
    print(f"\n{name}:")
    print(table[columns].to_string(index=False, float_format="{:.4g}".format))


def main() -> None:
    first = pd.read_csv(RESULTS / "first_order_cohort" / "dataset_metrics.csv")
    first = first.rename(columns={f"vmle_{s}": s for s in STATISTICS} | {"phase_locking_1_1_mean": "phase_locking_mean"})
    first = cc.add_coupling(first, "Global", 1)
    first_subject = first.groupby(["subject", "condition"])[STATISTICS + COUPLING].mean().reset_index()
    report("first_order_statistics", compare(first_subject, [], STATISTICS, []))
    print(f"lowest d_1 in any dataset: {first['direction_fraction'].min():.4f}")

    first_networks = cc.add_coupling(pd.read_csv(RESULTS / "first_order_coupling" / "subject_condition_coupling.csv"), "network", 1)
    report("first_order_coupling", coupling_table(first_subject, first_networks, []))

    second = pd.read_csv(RESULTS / "second_order_cohort" / "dataset_metrics.csv")
    second = second.rename(columns={f"mode_{s}": s for s in STATISTICS})
    second_subject = second.groupby(["subject", "condition", "mode"])[STATISTICS].mean().reset_index()
    report("second_order_statistics", compare(second_subject, ["mode"], STATISTICS, ["mode"]))
    print("lowest d_m in any dataset:", second.groupby("mode")["direction_fraction"].min().round(4).to_dict())

    coupling = RESULTS / "second_order_coupling"
    second_global = cc.add_coupling(pd.read_csv(coupling / "mode_order_parameter_dataset.csv"), "Global", 2)
    second_global = second_global.groupby(["subject", "condition", "mode"])[COUPLING].mean().reset_index()
    second_networks = cc.read_network_coupling(coupling / "mode_network_dataset.csv", 2)
    second_networks = second_networks.groupby(["subject", "condition", "mode", "network"])[COUPLING].mean().reset_index()
    report("second_order_coupling", coupling_table(second_global, second_networks, ["mode"]))
    print(f"\nSaved tables to {OUTPUT}")


if __name__ == "__main__":
    main()
