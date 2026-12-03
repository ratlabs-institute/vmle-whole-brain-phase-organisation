"""Region names and network groups of the combined Schaefer-Tian atlas.

The atlas is Schaefer's 7-network release, so each cortical region's name carries its
Yeo-7 network ("7Networks_LH_Vis_1" belongs to "Vis"). The 50 subcortical Tian regions
form a single "Subcortex" group: they are grouped anatomically, as no established mapping
of individual Tian regions onto Yeo cortical networks exists. That gives 8 networks.
"""

from __future__ import annotations

import h5py
import numpy as np

from .hcp_data import find_runs

NETWORKS_NUMBERED = ["Cont", "Default", "DorsAttn", "Limbic", "SalVentAttn", "SomMot", "Subcortex", "Vis"]
"""The 8 networks in the order they are numbered 1-8 in figures and tables."""
NETWORK_NUMBER = {network: index + 1 for index, network in enumerate(NETWORKS_NUMBERED)}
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


def region_names(atlas: str, subjects: list[str]) -> list[str]:
    """Return an atlas's region names, read from the first participant's first run."""
    path = dict(find_runs(subjects[0]))["R1"]
    with h5py.File(path, "r") as f:
        names = f[atlas]["roi_names"][:]
    return [n.decode() if isinstance(n, bytes) else n for n in names]


def full_brain_groups(names: list[str], resolution: str = "low") -> np.ndarray:
    """Return the network (one of the 7 Yeo networks, or "Subcortex") of every region.

    Only the 7-network grouping ("low") exists; the argument is kept so result files keep
    their "_low" names.
    """
    if resolution != "low":
        raise ValueError(f"Only the 7-network grouping ('low') is available, got {resolution!r}")
    return np.array(
        [name.split("_")[2] if name.startswith("7Networks_") else "Subcortex" for name in names]
    )
