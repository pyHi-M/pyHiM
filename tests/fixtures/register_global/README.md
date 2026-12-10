# Global registration reference

These references use the small_dataset inputs and projection outputs from
pyhim-small-dataset commit 66db5bd3335fe4c7c18be3cc13f71f55a2e38dfa,
with the development implementation at 837b606. The scientific stack is
Python 3.9.25, NumPy 1.26.4, SciPy 1.13.1, Astropy 6.0.1,
Photutils 1.11.0 and scikit-image 0.19.2.

The external reference predates current projection/registration processing,
the configured alignImages output prefix, ECSV summaries, and diagnostics for
the reference cycle. The test now checks the full set of 14 data files plus
the shift plot in the configured folder. Registration algorithms are unchanged
except for avoiding empty reductions when no blocks qualify for polling.

arrays.npz contains the small block diagnostics, compared numerically.
registered_images.json contains shapes, dtypes and SHA256 hashes of the full
registered image arrays in C order, preserving exact pixel regression checks
without committing several megabytes of redundant images. alignImages.json
and alignImages.ecsv retain all shifts and summary measurements. The reference
cycle's relative shift map is zero rather than NaN after the empty-poll fix.
