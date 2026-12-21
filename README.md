# A Toroidal Formulation of Laplacian Eigenmaps Captures Condition-Dependent Whole-Brain Phase Organisation

Marat Akhmadejev and Renate Grüner, Department of Physics and Technology, University of Bergen.

This repository holds the code, analyses and manuscript of the first paper on von Mises Laplacian eigenmaps (vMLE), a method for describing whole-brain phase organisation.
The study applies vMLE to 7T fMRI from 177 participants of the Human Connectome Project, recorded at rest and during movie-watching.
It is part of the BrainSpace project of the RatLabs Institute, which develops methods for analysing and modelling the brain.

The paper: <https://ratlabs-institute.github.io/en/ratpress/vmle-whole-brain-phase-organisation/>

## Repository structure

| Path | Contents |
| --- | --- |
| `.env.example` | The HCP credentials the data steps need, to copy to `.env` |
| `src/analysis/` | The analysis framework: preprocessing, vMLE, order parameter, coupling, statistics and the shared figure style |
| `src/processing/` | Reading CIFTI files |
| `data/acquisition/` | Finding, fetching and parcellating HCP Young Adult data from the HCP S3 bucket |
| `data/processing/atlases/` | Building the Schaefer-400 + Tian-S3 atlas (450 regions, 7 Yeo networks plus subcortex) |
| `studies/` | One folder per study, with the scripts that produce every result in the paper, and `reproduce.py`, which runs them all |
| `paper/` | The manuscript: its content in `content/`, typeset with the RatPress template in `styles/ratpress/` |

Each study folder contains scripts named by what they do:

- `compute_*.py` compute results from the data and save them to the study's `results/` folder; some take hours to days.
- `analyse_*.py` and `check_*.py` compute statistics and checks from saved results and print the numbers reported in the paper.
- `figure_*.py` draw a paper figure from saved results and copy it to `paper/content/figures/`.

| Study | Contents |
| --- | --- |
| `studies/data_acquisition/` | Fetching the data used in the paper |
| `studies/preprocessing_validation/` | Validation of the narrowband phase extraction (Appendix A) |
| `studies/connectivity/` | Functional connectivity and brain-state similarity (Appendix B) |
| `studies/order_parameter/` | The Kuramoto order parameter, global and per network (Appendix C) |
| `studies/vmle/` | vMLE: eigenvalue spectrum, resolved order, first- and second-order representations (Results, Appendix D) |

## Setup

The code needs Python 3.12.
From the repository root:

```shell
python -m venv .venv
.venv\Scripts\activate            # Windows; on macOS and Linux: source .venv/bin/activate
pip install -r requirements.txt   # pinned dependencies, and the framework in src/ as an editable package
```

## Using vMLE on your own data

vMLE needs only the instantaneous phases of your signals, as an array of shape `(timepoints, regions)` in radians:

```python
import numpy as np
from analysis.vmle import complex_modes, vmle

eigenvalues, embedding = vmle(phases, kappa=0.15, n_modes=2)
modes = complex_modes(embedding)                # complex, shape (timepoints, 2)
radius, phase = np.abs(modes), np.angle(modes)  # how strongly each mode is expressed, and where it is in its rotation
```

The bandwidth `kappa` and the number of modes the data support are chosen against surrogates, as described in the paper's Methods; `studies/vmle/compute_example_sweep.py` does this for two recordings of one participant.
`analysis.preprocessing` has the band-pass filter and Hilbert transform used in the paper to get phases from time series.

## Reproducing the paper

One command runs the whole study, from fetching the data to drawing every figure:

```shell
cd studies
python reproduce.py
```

Before the first run, request HCP S3 access at <https://db.humanconnectome.org> (this requires accepting the HCP data use terms), copy `.env.example` to `.env` and fill in the credentials.
`python data/acquisition/hcp_young_adult/check_connection.py` checks that the credentials work.
The data are not redistributed here.

`reproduce.py` runs 53 steps in order, each script from its own folder, and stops at the first failure.
`python reproduce.py --list` shows the steps, `--from N` resumes at step N, and `--stage` runs only one stage:

1. **data**: build the Schaefer-400 + Tian-S3 atlas, list the HCP Young Adult fMRI files, and fetch the 7T resting-state and movie-watching runs (ICA-FIX cleaned, MSMSulc, 2 mm) of every participant with both. Each recording is parcellated as it is fetched, and only the parcellated time series are kept, in `data/library/hcp_young_adult/fmri/parcellated/` (described in `data/library/hcp_young_adult/metadata.md`).
2. **compute**: every result derived from the time series, saved to each study's `results/` folder. The vMLE bandwidth sweeps take the longest; they checkpoint their progress, so an interrupted run resumes where it stopped.
3. **analyse**: the statistics, tables and checks reported in the paper, printed and saved as CSV files.
4. **figure**: every paper figure, drawn from the saved results and copied into `paper/content/figures/`.

Each script can also be run on its own from its folder, for example `cd studies/vmle` then `python analyse_conditions.py`, once the steps before it have run.

### Figures

| Figure | Script |
| --- | --- |
| 1 | `studies/vmle/figure_framework.py` |
| 2 | `studies/vmle/figure_spectrum.py` |
| 3 | `studies/vmle/figure_mode_order.py` |
| 4 | `studies/vmle/figure_first_order_networks.py` |
| 5 | `studies/vmle/figure_second_order_mode_coupling.py` |
| 6 | `studies/vmle/figure_second_order_networks.py` |
| 7, 8, 9 | `studies/preprocessing_validation/figure_summary.py`, `figure_spectrum.py`, `figure_variance.py` |
| 10, 12 | `studies/connectivity/figure_connectivity.py` |
| 11 | `studies/connectivity/figure_variance.py` |
| 13, 14, 15 | `studies/order_parameter/figure_summary.py`, `figure_example.py`, `figure_variance.py` |
| 16 | `studies/vmle/figure_first_order_example.py` |
| 17, 18 | `studies/vmle/figure_first_order_variance.py` |
| 19 | `studies/vmle/figure_first_order_cluster_agreement.py` |
| 20 | `studies/vmle/figure_second_order_example.py` |
| 21, 22 | `studies/vmle/figure_second_order_variance.py` |
| 23 | `studies/vmle/figure_second_order_cluster_agreement.py` |

Figure 1 draws the brains on the fsLR 32k inflated surface from TemplateFlow, downloaded on the first run and cached in the ignored `data/processing/atlases/fsLR/` folder.
The rest-versus-movie statistics in the appendix tables come from each study's `analyse_conditions.py`.

All figures share one style, defined in `src/analysis/viz/style.py`, which bundles the Inter typeface (SIL Open Font Licence, `src/analysis/viz/fonts/`).

## Building the paper

The manuscript is written in `paper/content/` and typeset with the RatPress template in `paper/styles/ratpress/`, in a digital and a print version.
With a LaTeX distribution that provides `latexmk`, for example:

```shell
cd paper/styles/ratpress
latexmk -pdf main_digital_ratpress.tex
```

## Citation

Marat Akhmadejev and Renate Grüner. A Toroidal Formulation of Laplacian Eigenmaps Captures Condition-Dependent Whole-Brain Phase Organisation. RatPress, RatLabs Institute, 2026. <https://ratlabs-institute.github.io/en/ratpress/vmle-whole-brain-phase-organisation/>. Preprint.

```bibtex
@misc{akhmadejev2026vmle,
  title = {{A Toroidal Formulation of Laplacian Eigenmaps Captures Condition-Dependent Whole-Brain Phase Organisation}},
  author = {Akhmadejev, Marat and Grüner, Renate},
  year = {2026},
  howpublished = {RatPress, RatLabs Institute},
  note = {Preprint},
  url = {https://ratlabs-institute.github.io/en/ratpress/vmle-whole-brain-phase-organisation/}
}
```

## Licence

The code is copyright (c) 2026 Marat Akhmadejev and released under the GNU General Public License, version 3 or later (see `LICENSE`).
The manuscript and its figures in `paper/` are released under CC BY-SA 4.0 (<https://creativecommons.org/licenses/by-sa/4.0/>).
The atlas file and the bundled typeface keep the licences of their sources (see `data/processing/atlases/README.md` and `src/analysis/viz/fonts/LICENSE.txt`).
