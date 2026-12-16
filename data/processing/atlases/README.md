# Atlases

Reproducible parcellation atlas for HCP Young Adult fMRI.

## Contents

| Path | Purpose |
| --- | --- |
| `schaefer_tian/` | Schaefer-400 cortical and Tian-S3 subcortical atlas, 450 regions |
| `atlas_inventory.csv` | Atlas registry and metadata |
| `atlas.py` | Registry lookup, path validation, and each region's network |
| `build_atlases.py` | Downloads and checks the atlas |

The atlas uses the full HCP 91,282-grayordinate axis, fs_LR 32k cortical locations plus the MNI 2 mm subcortical volume.
It is the 7-network Schaefer version, so each cortical region's name carries its Yeo-7 network, as in `7Networks_LH_Vis_1`.
The 50 subcortical regions form an eighth network, `Subcortex`.
`atlas.region_network` returns the network of any region.

## Getting the atlas

The atlas is the Schaefer-Tian file published by the Tian group, used unchanged.
To download it, run from the project root:

```shell
python data/processing/atlases/build_atlases.py
```

The script fetches the file from a fixed commit of the Tian repository and verifies its SHA-256 checksum.
It then checks the file's regions, coverage, grayordinate axis, and network names before saving it to `schaefer_tian/`.
The download is cached in the ignored `_sources/` folder.
The inflated fsLR 32k surface that Figure 1 is drawn on is downloaded from TemplateFlow by `studies/vmle/figure_framework.py` and cached in the ignored `fsLR/` folder.

## Licence

The atlas file is redistributed unchanged under the licences of its sources:

- The subcortical regions come from the Melbourne Subcortex Atlas (<https://github.com/yetianmed/subcortex>), under the Melbourne Subcortex Atlas License, which asks every publication using the atlas to cite Tian, Y., Margulies, D.S., Breakspear, M. & Zalesky, A. Topographic organization of the human subcortex unveiled with functional connectivity gradients. Nat. Neurosci. 23, 1421-1432 (2020).
- The cortical regions are the Schaefer 2018 parcellation from the Computational Brain Imaging Group (<https://github.com/ThomasYeoLab/CBIG>), whose repository is under the MIT Licence, Copyright (c) 2016 Computational Brain Imaging Group (CBIG); its authors ask users to cite Schaefer, A. et al. Local-global parcellation of the human cerebral cortex from intrinsic functional connectivity MRI. Cereb. Cortex 28, 3095-3114 (2018).

