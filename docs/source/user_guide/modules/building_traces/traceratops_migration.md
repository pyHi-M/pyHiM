# Migrating trace analysis to traceratops

pyHiM still creates chromatin traces with `pyhim -C build_traces` and
generates matrices with `pyhim -C build_matrix`. Standalone post-processing
commands now come from traceratops. Run them directly in the same environment
as pyHiM.

## Choose the compatible traceratops version

The current Python 3.11 installer includes traceratops. For pyHiM 1.0 and
Python 3.9, follow the [older-version installation instructions](../../../getting_started/quick_install.md#environment-for-python-39-older-versions-of-pyhim)
to install traceratops v1.0.1. Run `trace_analyzer --help` in your active environment
to check the command. See the [v1.0.1 trace command documentation](https://github.com/pyHi-M/traceratops/blob/v1.0.1/docs/source/scripts/trace.md)
for usage with that release.

## Command replacements

| Old pyHiM script or guide name | Command in traceratops v1.0.1 |
| --- | --- |
| `trace_analyzer.py` (documented as `trace_analyser`) | `trace_analyzer` |
| `trace_assign_mask.py` | `trace_assign_mask` |
| `trace_filter.py` | `trace_filter` |
| `trace_filter_advanced.py` | `trace_filter_advanced` |
| `trace_merge.py` | `trace_merge` |
| `trace_plot.py` | `trace_plot` |
| `trace_to_matrix.py` | `trace_to_matrix` |
| `analyze_localizations.py` | `localization_analyzer` |
| `localization_merge.py` | `localization_merge` |

The `trace_combinator.py` command was removed and has no same-name replacement
in v1.0.1. For combining selected trace tables, see `trace_merge --help` and
choose your input files explicitly. The old `folders2Load.json` workflow does
not carry over to that command.

For Python imports, the trace and localization table classes now live in
`traceratops.core.chromatin_trace_table` and
`traceratops.core.localization_table`, respectively.
