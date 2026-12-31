# Building chromatin traces



## Pre-processing

Two methods are used for pre-processing localization tables.

- `filter_localizations`: removes localizations that do not achieve a user-defined threshold of intensity.
- `register_localizations`: applies local registration corrections to a localization table.



## Building and processing trace tables

The main method for building chromatin traces is `build_traces`.

`build_traces` also supports optional BED-driven barcode/genomic annotation through the `barcode_coordinates_BEDfile` parameter in `buildsPWDmatrix` (see the detailed `build_traces` page below).

For standalone trace analysis, filtering, and plotting, see the
[traceratops migration guide](building_traces/traceratops_migration.md).

## Building pairwise distance maps

Run `pyhim -C build_matrix` as part of the pyHiM pipeline, or use the standalone
traceratops command `trace_to_matrix` to process existing trace tables.

## Detailed description of methods and scripts

```{toctree}
:maxdepth: 1

building_traces/merge_inputs
building_traces/filter_localizations
building_traces/register_localizations
building_traces/build_traces
building_traces/traceratops_migration
building_traces/build_matrices
```
