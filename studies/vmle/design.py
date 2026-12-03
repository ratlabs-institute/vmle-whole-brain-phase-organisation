"""Shared settings of the vMLE compute scripts: the representative participant and runs,
the atlas, the bandwidth grid, surrogate count, confidence level, seed and results folder.

ATLAS_LABEL is only written into the result manifests.
"""

from pathlib import Path

import numpy as np

SUBJECT = "159239"
RUNS = ("R1", "M1")
ATLAS_LABEL = "Functional"
ATLAS = "Schaefer7Networks-Tian_400parcels-S3_dense-fsLR32k"

KAPPAS = np.round(np.arange(0.01, 2.001, 0.01), 2)
MAX_MODES = 10
N_SURROGATES = 100
CONFIDENCE = 0.95
MIN_INTERVAL_GRID_POINTS = 2
SEED = 20261009
DT = 1.0

RESULTS = Path(__file__).with_name("results")

