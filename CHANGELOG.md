# Changelog

## [Unreleased]

### Added

- Cellpose 3.1.1.3 for 3D mask segmentation and Spotiflow 0.6.5 for 3D spot
  localization. Select the backend, model and device in `parameters.json`.
- Spotiflow confidence scores and optional native subpixel coordinates.
  Gaussian refinement remains the default. The Spotiflow tutorial compares
  coordinate accuracy with and without refinement.
- NVIDIA environments with CUDA 11.8 or 12.8 for the PyTorch backends.
  pyHiM prepares the CUDA libraries before loading TensorFlow. The GPU guide
  explains device selection and how to keep TensorFlow and StarDist on CPU.
- Per-image timing for preprocessing, detection and postprocessing.

### Changed

- The uv installer now uses Python 3.11 and includes Cellpose and Spotiflow in
  the default CPU environment. A separate CPU installer omits both packages.
  The default environment includes compatible apiFISH and traceratops versions.
  See the [installation guide](docs/source/getting_started/quick_install.md)
  for environment choices, pretrained models and older Python 3.9 installations.
- StarDist remains the default 3D mask and spot detector. Select Cellpose or
  Spotiflow in the configuration file to use the new backends.
- Documentation builds and the standalone Jupyter tutorial environment use
  Python 3.11.

### Fixed

- 3D watershed deblending computes distances across the whole volume so
  splitting work into chunks cannot drop spots at chunk boundaries.

## [1.0.0] - 2026-12-30

This release establishes the 1.0 compatibility boundary for the extraction of
standalone trace analysis into traceratops. See the
[migration guide](docs/source/user_guide/modules/building_traces/traceratops_migration.md)
for command replacements and installation instructions.

### Changed

- Standalone trace analysis and plotting now live in traceratops. Python imports
  for localization and chromatin trace tables moved to `traceratops.core`.
- Localization and local registration outputs use `.ecsv` filenames. Preserve old
  runs before migrating. Legacy `.dat` files can be read as ECSV only when they
  actually contain ECSV data. The tutorial helper validates and rewrites that
  format. `build_traces` retains aggregate legacy ECSV input support.
- Python 3.9 remains the supported installer baseline, using apiFISH 0.7.0 and
  traceratops v1.0.1. Install traceratops from its Git tag as documented. The PyPI
  traceratops 2 release requires Python 3.11 or newer.
- Global registration supports 3D shifts and configurable Z signal polling.
  Local registration supports rectangular block grids and threaded alignment.
- 3D localization includes deblending and spot quality measurements, with
  consistent Z sampling and focus-window handling.

### Added

- Single-image processing through `-I/--inputFile` for supported 3D routines and
  `merge_inputs` for aggregating per-image localization and registration tables.
  Existing aggregates are preserved. Move stale aggregates aside to rebuild.
- BED-based genomic annotation and explicit mask voxel sizes for trace building.
- Mask shifting, GPU selection instructions, reproducible documentation builds,
  strict documentation CI, and a release-compatible executable 3D tutorial.

### Fixed

- Registration, mask assignment, and localization regressions, including legacy
  tessellation settings and current image-processing APIs.
- Scientific regression checks now validate current outputs with portable
  numerical references and explicit localization coverage criteria.
- API documentation imports, broken references, tutorial inputs and output paths.

### Removed

- Standalone post-processing and plotting scripts extracted to traceratops.
  `trace_combinator` has no same-name replacement. See the migration guide for
  the explicit-input `trace_merge` workflow and other renamed commands.
