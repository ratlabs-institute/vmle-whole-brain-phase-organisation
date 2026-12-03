"""
Per-subject rest-vs-movie differences for the preprocessing validation metrics (gamma, V1, V2, V3).

Each subject's four runs per condition are pooled first (mean), so rest and movie are compared paired across subjects rather than across runs.
Also gives the per-condition mean +/- s.d. across subjects and the worst single dataset per condition (lowest gamma, V1, V2 and highest V3), the R/M and minimum rows of the preprocessing validation table (Appendix A).
Reads compute_validation.py's validation_table.csv.

Usage
-----
    python analyse_conditions.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

CONDITIONS = {"rest": ["R1", "R2", "R3", "R4"], "movie": ["M1", "M2", "M3", "M4"]}
METRICS = ["gamma", "V1", "V2", "V3"]
RESULTS_DIR = Path(__file__).with_name("results")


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


def paired_differences(table: pd.DataFrame) -> pd.DataFrame:
    """Return one row per subject/metric: rest - movie, and both values."""
    run_to_condition = {
        run: condition for condition, runs in CONDITIONS.items() for run in runs
    }
    table = table.copy()
    table["condition"] = table["run"].map(run_to_condition)
    pooled = table.groupby(["subject", "condition"])[METRICS].mean()

    rows = []
    for metric in METRICS:
        wide = pooled[metric].unstack("condition")
        for subject, row in wide.iterrows():
            rows.append(
                {
                    "subject": subject,
                    "metric": metric,
                    "rest": row["rest"],
                    "movie": row["movie"],
                    "difference": row["rest"] - row["movie"],
                }
            )
    return pd.DataFrame(rows)


def condition_summary(table: pd.DataFrame, differences: pd.DataFrame) -> pd.DataFrame:
    """Per condition: mean and s.d. across subjects, and the worst of its 708 datasets."""
    condition = table["run"].str[0].map({"R": "rest", "M": "movie"})
    worst = table.groupby(condition)[METRICS].agg(["min", "max"])
    rows = []
    for name in CONDITIONS:
        for metric in METRICS:
            values = differences.loc[differences.metric == metric, name]
            rows.append(
                {
                    "condition": name,
                    "metric": metric,
                    "mean": values.mean(),
                    "std": values.std(),
                    "worst_dataset": worst.loc[name, (metric, "max" if metric == "V3" else "min")],
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    table = pd.read_csv(RESULTS_DIR / "validation_table.csv")
    differences = paired_differences(table)
    differences.to_csv(RESULTS_DIR / "paired_differences.csv", index=False)

    summary = condition_summary(table, differences)
    summary.to_csv(RESULTS_DIR / "condition_summary.csv", index=False)
    print("Per condition: mean, s.d. across subjects, and worst dataset (lowest gamma/V1/V2, highest V3):")
    print(summary.to_string(index=False, float_format="{:.6f}".format))
    print()

    print("Paired rest-minus-movie difference, per subject:")
    summary_rows = []
    for metric in METRICS:
        d = differences.loc[differences.metric == metric, "difference"]
        _, p = stats.wilcoxon(d)
        summary_rows.append(
            {
                "metric": metric,
                "mean_diff": d.mean(),
                "std_diff": d.std(),
                "fraction_rest_gt_movie": (d > 0).mean(),
                "wilcoxon_p": p,
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary["q_fdr"] = false_discovery_rate(summary["wilcoxon_p"].to_numpy())
    summary.to_csv(RESULTS_DIR / "paired_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
