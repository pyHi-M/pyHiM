# Localize 2D reference

`inhomogeneous/data/segmentedObjects_barcode.ecsv` records the inhomogeneous
localization results for the inputs in pyhim-small-dataset commit
`66db5bd3335fe4c7c18be3cc13f71f55a2e38dfa`, using the scientific stack documented
in `install_pyhim_uv.sh`: Python 3.9, NumPy 1.26.4, SciPy 1.13.1,
Astropy 6.0.1 and Photutils 1.11.0.

The external dataset's old `.dat` reference was generated with Photutils 1.1
and contains 511 detections. Photutils 1.5 and 1.11 both produce 562 detections
for these inputs. The localization algorithm is unchanged. This fixture updates
the expected table for the documented environment and the ECSV filename migration.
Run metadata is omitted and UUIDs are placeholders; the test compares all other
columns, including detection counts and coordinates, with a 1e-12 tolerance.
