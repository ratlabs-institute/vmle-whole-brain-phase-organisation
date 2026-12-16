"""Reproduce the paper from scratch: fetch the data, then compute, analyse and draw every result.

Runs every step in order, each script from its own folder, and stops at the first failure.
The data steps need HCP credentials in `.env` (see `.env.example`). The vMLE bandwidth sweeps
take the longest; they checkpoint their progress, so an interrupted run can be resumed with
--from.

Usage, from this folder
-----------------------
    python reproduce.py                  # everything, from fetching the data to the figures
    python reproduce.py --list           # show the numbered steps
    python reproduce.py --from 12        # resume at step 12
    python reproduce.py --stage analyse  # only the analyse_/check_ steps (or: data, compute, figure)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# (stage, script relative to the repository root, arguments), in the order they must run.
STEPS = [
    # Data: build the atlas, list the HCP files, fetch and parcellate the 7T rest and movie runs.
    ("data", "data/processing/atlases/build_atlases.py", []),
    ("data", "data/acquisition/hcp_young_adult/catalog.py", ["fmri"]),
    ("data", "studies/data_acquisition/fetch_data.py", []),
    # Compute: everything derived from the parcellated time series.
    ("compute", "studies/preprocessing_validation/compute_validation.py", []),
    ("compute", "studies/connectivity/compute_connectivity.py", []),
    ("compute", "studies/order_parameter/compute_order_parameter.py", []),
    ("compute", "studies/order_parameter/compute_example.py", []),
    ("compute", "studies/vmle/compute_cohort_sweep.py", []),
    ("compute", "studies/vmle/compute_example_sweep.py", []),
    ("compute", "studies/vmle/compute_cohort_sweep_full.py", []),
    ("compute", "studies/vmle/compute_spectrum.py", []),
    ("compute", "studies/vmle/compute_spectrum_random_null.py", []),
    ("compute", "studies/vmle/compute_spectrum_shift_null.py", []),
    ("compute", "studies/vmle/compute_first_order_example.py", []),
    ("compute", "studies/vmle/compute_second_order_example.py", []),
    ("compute", "studies/vmle/compute_first_order_cohort.py", []),
    ("compute", "studies/vmle/compute_first_order_coupling.py", []),
    ("compute", "studies/vmle/compute_second_order_cohort.py", []),
    ("compute", "studies/vmle/compute_second_order_coupling.py", []),
    # Analyse: the statistics, tables and checks reported in the paper.
    ("analyse", "studies/preprocessing_validation/analyse_conditions.py", []),
    ("analyse", "studies/connectivity/analyse_conditions.py", []),
    ("analyse", "studies/order_parameter/analyse_conditions.py", []),
    ("analyse", "studies/order_parameter/check_phase_encoding.py", []),
    ("analyse", "studies/vmle/analyse_mode_order.py", []),
    # The chance levels come first: every coupling analysis is taken relative to them.
    ("analyse", "studies/vmle/analyse_chance_levels.py", []),
    ("analyse", "studies/vmle/analyse_conditions.py", []),
    ("analyse", "studies/vmle/analyse_first_order_coupling.py", []),
    ("analyse", "studies/vmle/analyse_first_order_clusters.py", []),
    ("analyse", "studies/vmle/check_first_order_cluster_count.py", []),
    ("analyse", "studies/vmle/analyse_second_order_coupling.py", []),
    ("analyse", "studies/vmle/analyse_second_order_clusters.py", []),
    ("analyse", "studies/vmle/check_second_order_cluster_count.py", []),
    ("analyse", "studies/vmle/analyse_second_order_regimes.py", []),
    # Figures: drawn from the saved results and copied into paper/content/figures.
    ("figure", "studies/vmle/figure_framework.py", []),
    ("figure", "studies/preprocessing_validation/figure_summary.py", []),
    ("figure", "studies/preprocessing_validation/figure_spectrum.py", []),
    ("figure", "studies/preprocessing_validation/figure_variance.py", []),
    ("figure", "studies/connectivity/figure_connectivity.py", []),
    ("figure", "studies/connectivity/figure_variance.py", []),
    ("figure", "studies/order_parameter/figure_summary.py", []),
    ("figure", "studies/order_parameter/figure_example.py", []),
    ("figure", "studies/order_parameter/figure_variance.py", []),
    ("figure", "studies/vmle/figure_spectrum.py", []),
    ("figure", "studies/vmle/figure_mode_order.py", []),
    ("figure", "studies/vmle/figure_first_order_example.py", []),
    ("figure", "studies/vmle/figure_first_order_networks.py", []),
    ("figure", "studies/vmle/figure_first_order_variance.py", []),
    ("figure", "studies/vmle/figure_first_order_cluster_agreement.py", []),
    ("figure", "studies/vmle/figure_second_order_example.py", []),
    ("figure", "studies/vmle/figure_second_order_mode_coupling.py", []),
    ("figure", "studies/vmle/figure_second_order_networks.py", []),
    ("figure", "studies/vmle/figure_second_order_variance.py", []),
    ("figure", "studies/vmle/figure_second_order_cluster_agreement.py", []),
]
STAGES = ("data", "compute", "analyse", "figure")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce every result and figure in the paper.")
    parser.add_argument("--list", action="store_true", help="show the numbered steps and exit")
    parser.add_argument("--from", dest="start", type=int, default=1, help="start at this step number")
    parser.add_argument("--stage", choices=STAGES, help="run only the steps of this stage")
    arguments = parser.parse_args()

    steps = list(enumerate(STEPS, start=1))
    if arguments.list:
        for number, (stage, script, args) in steps:
            print(f"{number:3d}  {stage:8s} {' '.join([script, *args])}")
        return

    selected = [
        (number, step) for number, step in steps
        if number >= arguments.start and (arguments.stage is None or step[0] == arguments.stage)
    ]
    for number, (stage, script, args) in selected:
        path = REPO / script
        print(f"\n[{number}/{len(STEPS)}] {stage}: {script}", flush=True)
        started = time.time()
        result = subprocess.run([sys.executable, path.name, *args], cwd=path.parent)
        if result.returncode != 0:
            sys.exit(f"Step {number} failed: {script}. Fix it, then resume with --from {number}.")
        print(f"[{number}/{len(STEPS)}] done in {time.time() - started:.0f} s", flush=True)
    print("\nAll steps done. Build the paper from paper/styles/ (see README.md).")


if __name__ == "__main__":
    main()
