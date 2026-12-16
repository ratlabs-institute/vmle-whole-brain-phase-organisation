"""The combined coupling measure: radius correlation and phase-locking, each rescaled so that
chance level is 0 and perfect coupling 1, then averaged,

    C = ((c - c0) / (1 - c0) + (p - p0) / (1 - p0)) / 2,

with c the radius correlation, p the phase-locking value, and c0 and p0 their chance levels
for the same mode (the first-order mode, or second-order mode 1 or 2) and target (the global
order parameter or one network's), from results/chance_levels/summary.csv
(analyse_chance_levels.py). The measure is linear in c and
p, so it can be computed per dataset and then averaged, or the other way round.

Used for the coupling of the vMLE modes with the global and network order parameters, not for
the coupling between the two second-order modes, where the two measures diverge.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

CHANCE_LEVELS = Path(__file__).with_name("results") / "chance_levels" / "summary.csv"

COUPLING = "coupling_mean"
RADIUS = "radius_correlation_mean"
LOCKING = "phase_locking_mean"
# The measures of the network analyses, the combined one first, and their labels.
MEASURES = [COUPLING, RADIUS, LOCKING]
LABELS = {COUPLING: "Coupling", RADIUS: "Radius correlation", LOCKING: "Phase-locking"}
SHORT_LABELS = {COUPLING: "Coupling", RADIUS: "Radius corr.", LOCKING: "Phase-locking"}
# Chance level of each measure, as drawn in the figures: 0 for the combined measure by
# construction, and the values stated in the paper for the two others.
CHANCE_LINE = {COUPLING: 0.0, RADIUS: 0.0, LOCKING: 0.5}

# Full network names, as used by the analysis scripts, to the short names of the chance table.
SHORT_NAME = {
    "Global": "Global",
    "Control": "Cont",
    "Default mode": "Default",
    "Dorsal attention": "DorsAttn",
    "Limbic": "Limbic",
    "Salience/ventral attention": "SalVentAttn",
    "Somatomotor": "SomMot",
    "Subcortex": "Subcortex",
    "Visual": "Vis",
}


def chance_levels() -> pd.DataFrame:
    """Chance levels of radius correlation and phase-locking, indexed by target order, mode
    and target short name."""
    table = pd.read_csv(CHANCE_LEVELS).set_index(["order", "mode", "target"])
    return table.rename(columns={f"{RADIUS}_mean": RADIUS, f"{LOCKING}_mean": LOCKING})[[RADIUS, LOCKING]]


def combine(radius: pd.Series, locking: pd.Series, target: pd.Series, order: int, mode: pd.Series) -> pd.Series:
    """The combined coupling for each row, given its radius correlation, phase-locking,
    target (short or full network name, or 'Global') and mode of the given target order."""
    chance = chance_levels()
    keys = pd.MultiIndex.from_arrays([
        pd.Series(order, index=target.index), mode, target.map(lambda name: SHORT_NAME.get(name, name)),
    ])
    missing = sorted(set(keys) - set(chance.index))
    if missing:
        raise ValueError(f"No chance level for {missing}")
    c0 = pd.Series(chance[RADIUS].reindex(keys).to_numpy(), index=target.index)
    p0 = pd.Series(chance[LOCKING].reindex(keys).to_numpy(), index=target.index)
    return ((radius - c0) / (1 - c0) + (locking - p0) / (1 - p0)) / 2


def add_coupling(table: pd.DataFrame, target: str | pd.Series, order: int) -> pd.DataFrame:
    """A copy of the table with the combined coupling added as COUPLING. target is the column
    holding each row's target, or one target name for every row; order is the target order
    (1 or 2), and each row's mode is its 'mode' column, or mode 1 if there is none."""
    table = table.copy()
    targets = table[target] if isinstance(target, str) and target in table else pd.Series(target, index=table.index)
    modes = table["mode"] if "mode" in table else pd.Series(1, index=table.index)
    table[COUPLING] = combine(table[RADIUS], table[LOCKING], targets, order, modes)
    return table


def read_network_coupling(path: Path, order: int) -> pd.DataFrame:
    """A dataset-level network coupling table of the given target order (with a 'network'
    column of short names), with the combined coupling added."""
    return add_coupling(pd.read_csv(path), "network", order)


def main() -> None:
    """Prints the combined coupling of the chance pairings (results/chance_levels/pairs.csv):
    0 on average by construction, with the spread a single dataset shows at chance."""
    pairs = pd.read_csv(CHANCE_LEVELS.with_name("pairs.csv"))
    pairs = pd.concat([add_coupling(pairs[pairs.order == order], "target", order) for order in sorted(pairs.order.unique())])
    by_target = pairs.groupby(["order", "mode", "target"])[COUPLING].describe(percentiles=[0.05, 0.95])
    print(by_target.round(3).to_string())
    for (order, mode), group in pairs.groupby(["order", "mode"]):
        overall = group[COUPLING]
        print(f"\norder {order}, mode {mode}, all targets: mean {overall.mean():.3f}, s.d. {overall.std():.3f}, "
              f"5th-95th percentile {overall.quantile(0.05):.3f} to {overall.quantile(0.95):.3f}, n = {len(overall)}")


if __name__ == "__main__":
    main()
