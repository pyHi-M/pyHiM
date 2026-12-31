# Changelog

## [Unreleased]

Development changes for the next release will be recorded here.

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
