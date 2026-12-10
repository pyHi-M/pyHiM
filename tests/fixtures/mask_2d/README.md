# Mask 2D reference

`inhomogeneous_only/scan_001_DAPI_005_ROI_converted_decon_ch00_Masks.npz`
contains the exact label image under the key `mask`, compressed without loss.
It uses the input from pyhim-small-dataset commit
`66db5bd3335fe4c7c18be3cc13f71f55a2e38dfa` and the stack documented in
`install_pyhim_uv.sh`: Python 3.9, NumPy 1.26.4, SciPy 1.13.1,
Astropy 6.0.1, Photutils 1.11.0 and scikit-image 0.19.2.

The legacy `tesselation: false` setting is honored: no Voronoi expansion is
applied. The external reference contains 26 regions and matches Photutils 1.1
pixel for pixel after this setting is honored. Photutils 1.11 produces 29
regions with the same segmentation code and parameters. This fixture records
that current behavior; the test checks every label pixel exactly.

`inhomogeneous_tesselation/scan_001_DAPI_005_ROI_converted_decon_ch00_Masks.npz`
contains the corresponding tessellated label image, also under `mask`. Both
inhomogeneous modes use identical registered input pixels and segmentation
parameters; this mode enables `tesselation: true`. Its reference is derived by
applying `tessellate_masks` to the validated 29-region non-tessellated fixture.
As a compatibility check, applying the same tessellation function to the old
26-region mask reproduces the external tessellation reference pixel for pixel.
The current fixture contains 29 regions and 164017 foreground pixels; the test
compares the full label image exactly.
