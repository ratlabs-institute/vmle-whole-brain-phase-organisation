"""Resolved mode order across the cohort, and the bandwidth selected for each target order.

Reproduces the resolved-order numbers in the Results, including the stability and kappa_M
behind Figure 3f, g:
- for every dataset, the largest order reached anywhere in the bandwidth sweep, its
  counts, and how many datasets reach at least each order;
- for each target order M and condition, kappa_M selected exactly as in the cohort
  scripts (first interval of at least MIN_INTERVAL_GRID_POINTS equal-order grid points
  with order >= M), with n, stability % (n over datasets reaching order M anywhere in
  the sweep), mean +/- s.d., median, 5th-95th percentile and range of kappa_M;
- the 5th-95th percentile of kappa_M pooled over both conditions;
- the maximum resolved order averaged per participant and condition, compared between
  rest and movie with analysis.paired_comparison (d_z and its 95% CI).

Reads the full bandwidth sweep in results/cohort_sweep_full/ (compute_cohort_sweep_full.py).
Writes to results/:
    mode_order_table.csv            each dataset's maximum order and the kappa it is reached at
    mode_order_prevalence.csv       datasets reaching at least each order, overall and by condition
    mode_order_kappa_support.csv    per maximum order, the fraction of its datasets resolving it
                                    at each kappa
    mode_order_kappa_by_order.csv   stability % and kappa_M by target order and condition

Usage
-----
    python analyse_mode_order.py
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from analysis.hcp_data import RUN_LABELS
from analysis.paired_comparison import paired_comparison
from analysis.vmle_selection import select_target_order

from compute_first_order_cohort import MIN_INTERVAL_GRID_POINTS, SWEEP, _scan

HERE = Path(__file__).parent
RESULTS = HERE / "results"
SWEEP_DIR = RESULTS / "cohort_sweep_full"


def condition_of(run: str) -> str:
    return "rest" if run.startswith("R") else "movie"


def maximum_orders() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, int]:
    """Each dataset's largest order anywhere in the sweep.

    Returns the table (one row per dataset), every dataset's order at each kappa
    (datasets by kappas, in the table's row order), the kappa grid and the largest
    number of modes the sweep tests.
    """
    max_modes = json.loads((SWEEP_DIR / "manifest.json").read_text())["maximum_modes"]
    rows, profiles = [], []
    for path in sorted(SWEEP.glob("*.h5")):
        with h5py.File(path, "r") as archive:
            kappas = archive[f"{RUN_LABELS[0]}/kappas"][:]
            for run in RUN_LABELS:
                order = archive[f"{run}/supported_order"][:]
                best = int(order.argmax())
                profiles.append(order)
                rows.append({
                    "subject": archive.attrs["subject"], "run": run, "condition": condition_of(run),
                    "max_order": int(order[best]), "kappa_at_max_order": float(kappas[best]),
                })
    return pd.DataFrame(rows), np.stack(profiles), kappas, max_modes


def write_order_tables(table: pd.DataFrame, profiles: np.ndarray, kappas: np.ndarray, max_modes: int) -> None:
    """Save the per-dataset maxima, the prevalence of each order and its kappa support."""
    table.to_csv(RESULTS / "mode_order_table.csv", index=False)
    counts = table["max_order"].value_counts().sort_index()
    print("Datasets by maximum resolved order:")
    print(counts.to_string())
    print(
        f"Most common order: {counts.idxmax()} ({counts.max()}/{len(table)} datasets); "
        f"minimum: {table['max_order'].min()}; maximum: {table['max_order'].max()}"
    )

    orders = np.arange(1, max_modes + 1)
    reaching = {condition: table["condition"] == condition for condition in ("rest", "movie")}
    prevalence = pd.DataFrame({
        "order": orders,
        "datasets": [int((table["max_order"] >= order).sum()) for order in orders],
        "rest_datasets": [int(((table["max_order"] >= order) & reaching["rest"]).sum()) for order in orders],
        "movie_datasets": [int(((table["max_order"] >= order) & reaching["movie"]).sum()) for order in orders],
    })
    prevalence.insert(2, "fraction", prevalence["datasets"] / len(table))
    prevalence.to_csv(RESULTS / "mode_order_prevalence.csv", index=False)

    support_rows = []
    for order in sorted(table["max_order"].unique()):
        members = table["max_order"].to_numpy() == order
        fractions = (profiles[members] == order).mean(axis=0)
        support_rows.extend(
            {"maximum_order": int(order), "kappa": float(kappa), "fraction_at_maximum": float(fraction),
             "datasets": int(members.sum())}
            for kappa, fraction in zip(kappas, fractions)
        )
    pd.DataFrame(support_rows).to_csv(RESULTS / "mode_order_kappa_support.csv", index=False)


def selected_bandwidths() -> pd.DataFrame:
    """One row per dataset and target order it reaches anywhere in the sweep."""
    rows = []
    for path in sorted(SWEEP.glob("*.h5")):
        with h5py.File(path, "r") as archive:
            for run in RUN_LABELS:
                scan = _scan(archive[run])
                for order in range(1, int(scan.order.max()) + 1):
                    selection = select_target_order(scan, order, MIN_INTERVAL_GRID_POINTS)
                    rows.append({
                        "subject": path.stem, "run": run, "condition": condition_of(run),
                        "order": order, "kappa": np.nan if selection is None else selection.kappa,
                    })
    return pd.DataFrame(rows)


def summarise(kappas: pd.Series) -> dict[str, float]:
    selected = kappas.dropna()
    return {
        "n": len(selected), "stability_percent": 100 * len(selected) / len(kappas),
        "mean": selected.mean(), "std": selected.std(), "median": selected.median(),
        "q05": selected.quantile(0.05), "q95": selected.quantile(0.95),
        "minimum": selected.min(), "maximum": selected.max(),
    }


def main() -> None:
    maximum, profiles, kappa_grid, max_modes = maximum_orders()
    write_order_tables(maximum, profiles, kappa_grid, max_modes)

    selections = selected_bandwidths()
    table = pd.DataFrame([
        {"condition": condition, "order": order, **summarise(group["kappa"])}
        for (condition, order), group in selections.groupby(["condition", "order"], sort=False)
    ])
    table = table.sort_values(["condition", "order"], ascending=[False, True])
    table.to_csv(RESULTS / "mode_order_kappa_by_order.csv", index=False)
    print("\nkappa_M by target order:")
    print(table.to_string(index=False, float_format="{:.3f}".format))

    pooled = selections.groupby("order")["kappa"].quantile([0.05, 0.95]).unstack()
    print("\nkappa_M 5th-95th percentile, both conditions pooled:")
    print(pooled.loc[[1, 2]].to_string(float_format="{:.3f}".format))

    per_subject = maximum.groupby(["subject", "condition"])["max_order"].mean().unstack()
    result = paired_comparison(per_subject["rest"].to_numpy(), per_subject["movie"].to_numpy())
    print(
        f"\nMaximum resolved order per participant: rest {result['mean_a']:.2f}, movie {result['mean_b']:.2f}, "
        f"d_z {result['cohens_d']:+.2f} [{result['d_ci_low']:+.2f}, {result['d_ci_high']:+.2f}], p {result['p']:.2g}"
    )


if __name__ == "__main__":
    main()
