# Local registration reference

`alignImages_block3D.ecsv` records all 32 blocks (16 per non-reference cycle)
for the small_dataset inputs at pyhim-small-dataset commit
`66db5bd3335fe4c7c18be3cc13f71f55a2e38dfa`. Global XY shifts are supplied from
that dataset's `OUT/alignImages/data/shifts.json`, renamed to match the current
`outputFile: alignImages` setting. The test uses an independent input directory
so it can run alone or in any order.

The external `shifts_block3D.dat` predates development's direct 3D shift,
threaded block registration and background processing changes. This reference
was generated on development-based commit b4ed249 with Python 3.9.25,
NumPy 1.26.4, SciPy 1.13.1, Astropy 6.0.1, Photutils 1.11.0 and
scikit-image 0.19.2. No registration algorithm is changed by this test update.

The comparison sorts by cycle and block coordinates, checks the schema and
row count, compares identifiers exactly, and compares float32 measurements
with rtol=1e-6 and atol=1e-7 to allow rounding across platforms.

## RT27 reference with supplied global shifts

`with_global_block3D.ecsv` records 32 blocks for DAPI and RT26 using
`register_local/IN/with_global` from the same dataset commit. This input
includes `alignImages/data/register_global.json` with precomputed XY shifts
and uses RT27 as the reference. The table was generated with
`pyhim -C register_local` on development commit `d0e1d5b` using the Python 3.9
scientific stack above. The test compares all table columns and verifies
the four diagnostic PNGs for each aligned cycle.
