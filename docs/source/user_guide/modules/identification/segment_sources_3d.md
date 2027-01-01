# localize_3d

Detects barcode spots in 3D images and estimates subpixel coordinates.

```sh
pyhim -C localize_3d
```

Run global registration first. The routine reads barcode TIFFs, the parameter
file, and the global shift dictionary (by default `register_global/data/shifts.json`).

## Detection and quality measurements

Set `common.segmentedObjects._3Dmethod` to `stardist` (default),
`thresholding`, or `spotiflow`. StarDist and thresholding return labeled
volumes. Spotiflow returns point detections with confidence scores and uses
Gaussian refinement by default. See the [Spotiflow tutorial](../../../getting_started/tutorials/spotiflow.md)
for model and coordinate settings. Thresholding uses
`_3D_threshold_over_std`, `_3D_sigma`, and `_3D_boxSize` for background and
signal separation, and `_3D_area_min`, `_3D_area_max`, `_3D_nlevels`, and
`_3D_contrast` for component selection and deblending.

For labeled volumes, the routine further separates touching 3D components before measuring candidate
patches. It skips undersized patches and invalid centroids. Within each valid
patch it uses an Otsu threshold to measure foreground around the centroid.
`object_class` is 1 when the centroid falls in a foreground component and 0
otherwise. This is a quality annotation in the output table. Other columns
include SNR, the spot pixel percentage, patch size, intensity, skew, and
roundness. Gaussian fitting refines coordinates using the voxel dimensions
and the configured `_3D_psf_yx` and `_3D_psf_z`.

## Z sampling and focus window

`acquisition.zBinning` keeps every nth plane. The effective Z spacing for
fitting is `pixelSizeZ * zBinning`. If `segmentedObjects.reducePlanes` is
enabled, the routine also keeps a focus window whose configured size
`zProject.zwindows` is divided by `zBinning` and truncated to an integer.
Saved Z coordinates account for the start of the selected window.

## Outputs

| Path with the shipped parameters | Description |
| --- | --- |
| `localize_3d/data/localizations_3D_barcode.ecsv` | Aggregate localization coordinates and quality metrics. |
| `localize_3d/data/localizations_<image-stem>_3D_barcode.ecsv` | Per-image table when using `-I`. Run [merge_inputs](../building_traces/merge_inputs.md) before downstream processing. |
| `localize_3d/*_3DimageNlocalizations.png` | Localization diagnostic plots. |
