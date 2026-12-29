# Process individual images and merge their tables

Use `-I` (or `--inputFile`) with a TIFF **basename**, including the extension.
Run each command with the normal dataset and parameter file. Keep the
reference fiducial and global registration outputs in the dataset.

| Command | Image to select | Result |
| --- | --- | --- |
| `localize_3d` | One barcode image | Per-image localization ECSV |
| `register_local` | One target fiducial image | Per-image block registration ECSV |
| `mask_3d` | One DAPI or mask image | Per-image mask array, with no table to merge |

For example, after global registration:

```sh
pyhim -C localize_3d -I scan_001_RT26_005_ROI_converted_decon_ch01.tif
pyhim -C register_local -I scan_001_RT27_005_ROI_converted_decon_ch00.tif
```

Repeat for all required images. Then aggregate the per-image ECSV files before
filtering or registering localizations or building traces:

```sh
pyhim -C merge_inputs
```

| Folder and per-image pattern with the shipped parameters | Aggregate in the same folder |
| --- | --- |
| `localize_3d/data/localizations_*_3D_barcode.ecsv` | `localizations_3D_barcode.ecsv` |
| `register_local/data/shifts_*_block3D.ecsv` | `shifts_block3D.ecsv` |
| `localize_2d/data/localizations_*_2D_barcode.ecsv` (if present) | `localizations_2D_barcode.ecsv` |

Folder and prefix come from the corresponding segmentation or registration
settings. Whole-dataset runs already write aggregate tables. The merger skips
each aggregate that already exists, so it will leave stale aggregates untouched
when you add more per-image results. Move an old aggregate aside before
rebuilding it. If no matching inputs exist, the merger logs that and leaves the
aggregate absent. Mask arrays stay separate.
