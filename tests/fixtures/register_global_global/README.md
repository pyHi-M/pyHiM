# Global mode registration reference

Inputs: pyhim-small-dataset commit 66db5bd3335fe4c7c18be3cc13f71f55a2e38dfa,
register_global/IN/global. Pipeline: development-based 87d6336, Python 3.9.25,
NumPy 1.26.4, SciPy 1.13.1, Astropy 6.0.1, Photutils 1.11.0 and
scikit-image 0.19.2. No registration code changed for this test update.

The external reference contains seven outputs from the older pipeline.
The current pipeline projects raw stacks, includes the reference cycle and
applies shifts to the non-fiducial channels, producing 15 files. It writes
register_global.json with (z, y, x) shifts and an ECSV summary. The current
XY shifts differ from the legacy precomputed-projection reference by at most
0.07 pixels; the test additionally enforces agreement within 0.1 pixels.

manifest.json checks the exact file set and records each registered array's
shape, dtype and SHA256 of its C-order bytes, retaining exact pixel checks
without storing redundant images. PNGs are checked for readability because
plot layouts have changed. JSON shifts and the full ECSV summary are checked
against the included references. The block-mode test is unchanged.
