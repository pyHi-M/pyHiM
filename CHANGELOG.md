# Changelog

## [unrelease]

All notable changes to this project since the last release will be documented in this section.

### Changed

* Localization and registration table outputs now standardize on `.ecsv` filenames for compatibility with downstream traceratops processing.
* `filter_localizations`, `register_localizations`, `build_traces`, data discovery, and input-merging helpers now look for `.ecsv` localization and local-registration tables.
* Documentation and tests now reference `.ecsv` localization and registration table filenames.
* The standard Python 3.11 environment remains independent of optional Cellpose and Spotiflow dependencies.
* Added documented `parameters.json` settings for selecting Cellpose masks and Spotiflow localization, including their model, threshold, coordinate, and device options.
* Added GPU startup handling for the optional PyTorch backends and documented the separate TensorFlow/StarDist GPU limitations.

### Added

* Optional Cellpose 3.1.1.3 3D mask segmentation and Spotiflow 0.6.5 3D spot localization; StarDist and existing localization methods remain defaults.
* Separate Python 3.11 CPU, CUDA 11.8, and CUDA 12.8 environment selections for Cellpose and Spotiflow, with package pins and device setup.
* Spotiflow native subpixel coordinate export and confidence scores alongside the existing Gaussian-refined localization output.

## [Template] - YYYY-MM-DD

### Added

### Fixed

### Changed

### Removed
