# HCP Young Adult: data description

Facts about the files that are constant per modality, so they are not repeated in the catalog and inventory CSVs.
Read from the CIFTI headers of subjects 100307 (3T) and 547046 (7T), 2026-09-21. Source: S3 bucket `hcp-openaccess`, prefix `HCP_1200/`.
Availability is uneven across subjects, so the catalog records what exists per subject.

## fMRI

Files: `<subject>/MNINonLinear/Results/<run>/<run>_Atlas[_MSMAll]_hp2000_clean.dtseries.nii`

| | |
| --- | --- |
| Format | CIFTI-2 dense timeseries (`.dtseries.nii`) |
| Grayordinates | 91,282 (2 mm files) |
| Cortex | fs_LR 32k mesh, 32,492 vertices per hemisphere, medial wall excluded (29,696 left + 29,716 right) |
| Subcortex | 31,870 voxels on a 91x109x91 grid at 2 mm (standard MNI152 grid, from HCP `MNINonLinear`) |
| Timepoints | 1200 (3T rest), 900 (7T rest), ~921 (7T movie), 300 (7T retinotopy) |
| Preprocessing | HCP minimal preprocessing (Glasser 2013), then ICA-FIX (`_clean`); 2 mm surface and parcel-constrained smoothing already applied |
| Alignment | `MSMSulc` (default files, folding only) or `MSMAll` (folding, myelin, rfMRI) |

The 1.6 mm files (7T only) have 170,494 grayordinates, a different space, and are not
compatible with the atlases in `data/processing/atlases`. They are catalogued but out of scope.

## Parcellated files

Files: `<modality>/parcellated/<subject>/<raw filename without .dtseries.nii>.h5`, one per raw file,
listed in `<modality>/inventory.csv`. The raw files are not kept. Each parcel value is the mean over
the parcel's grayordinates.

Which files are fetched, and with which atlases, is set by the study scripts (for example
`studies/data_acquisition/fetch_data.py`). The inventory's `atlases` column lists the atlases
of each file.

```text
<file>.h5
  attrs: subject_id, s3_key, tr (seconds), n_timepoints
  /<atlas name>/data        (n_timepoints, n_parcels) float32
  /<atlas name>/roi_keys    (n_parcels,) integers, the atlas label key of each column
  /<atlas name>/roi_names   (n_parcels,) strings, the name of each column
```

- One group per atlas, named like the atlas file without `.dlabel.nii`.
- Never assume a column position: ROI order follows the atlas label keys, which differ between
  atlases (the Tian files number subcortex first). Look columns up by name.
- Parcels with no grayordinates in the atlas are absent, so a group can have fewer columns than the
  atlas's nominal parcel count.
- In Python: `inventory.load_data(row, atlas)` from `data/acquisition/hcp_young_adult` returns the
  data and the region names for one inventory row.
