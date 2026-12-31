# Spotiflow 3D localization

Install the CPU, CUDA 11.8 or CUDA 12.8 variant of the
[Python 3.11 Cellpose/Spotiflow environment](../../contributor/cellpose3_spotiflow_environment.md).
The standard pyHiM Python 3.11 environment does not install Spotiflow and
continues to provide the internal detector and StarDist. Older traceratops
table factories are supported during export: pyHiM appends the probability
column when missing. Update traceratops to use its new confidence filters/plots. Set `3Dmethod` in the
`segmentedObjects` section to `"spotiflow"`. Merge this example into your
existing `parameters.json`; retain acquisition, alignment and PSF settings:

```json
{
  "common": {
    "segmentedObjects": {
      "3Dmethod": "spotiflow",
      "spotiflow": {
        "model": "smfish_3d",
        "model_path": null,
        "prob_thresh": null,
        "min_distance": 1,
        "subpix": true,
        "coordinate_mode": "gaussian",
        "device": "cpu",
        "max_tile_size": null
      }
    }
  }
}
```

Per-label overrides under `labels.barcode.segmentedObjects` take precedence.
`mask_3d_method` still controls DAPI mask segmentation independently.

| Setting | Default | Meaning |
|---|---|---|
| `model` | `smfish_3d` | Pretrained 3D single-channel detector; suitability for your DNA-FISH images requires evaluation |
| `model_path` | `null` | Local Spotiflow model folder, including config, weights and optional thresholds; overrides model name |
| `prob_thresh` | `null` | Use model threshold; explicit float in [0,1] changes detection selection |
| `min_distance` | `1` | Positive integer minimum distance used for peak suppression, in detector pixels |
| `coordinate_mode` | `"gaussian"` | Gaussian refinement, or `"native"` to export Spotiflow subpixel coordinates without Gaussian fitting |
| `subpix` | `true` | Apply learned flow-based subpixel offsets |
| `device` | `cpu` | `cpu`, `auto`, or `cuda`; CUDA environment needed for GPU |
| `max_tile_size` | `null` | Optional positive integer tile-size limit to reduce inference memory |
| `window_radius` | derived | Optional three integers >=2 in ZYX pixels for measurement windows |

`3Dmethod: "spotiflow"` activates the model detector for `localize_3d`; the
other backends remain available by setting `3Dmethod` back to `"stardist"` or
`"thresholding"`. Put the settings under `common.segmentedObjects`, as shown,
or under `labels.barcode.segmentedObjects` to override only barcode defaults.
The label-specific values take precedence. `mask_3d_method` is independent and
continues to control DAPI mask segmentation.

By default, each measurement radius is twice the corresponding PSF radius divided
by voxel spacing, rounded up, with a minimum of two pixels. The Z spacing includes
`zBinning`. Clipped windows smaller than five voxels along any axis are rejected,
matching existing quality measurement constraints. A local Otsu component at the
rounded detection determines shape and intensity metrics. Missing components
produce invalid measurements/background classification. No synthetic instance
mask is used to relocate or deblend Spotiflow detections. Score thresholding
happens inside Spotiflow, so detections below that threshold are not exported.

## Weights and execution

Weights download separately from the package through GitHub releases. Set a
persistent cache with `export SPOTIFLOW_CACHE_DIR="$HOME/.cache/pyhim-spotiflow"`
in `~/.bashrc` or `~/.zshrc`, and export it explicitly in batch jobs. Set it
before Python starts. In the activated environment, prefetch with:

```bash
export SPOTIFLOW_CACHE_DIR="$HOME/.cache/pyhim-spotiflow"
python -c 'from spotiflow.model import Spotiflow; Spotiflow.from_pretrained("smfish_3d", map_location="cpu")'
```

For offline inference, transfer a complete compatible model folder and set
`model_path`. Models must be 3D with one input and output channel. The detector
runs on the aligned, Z-subsampled image with its own normalization; thresholding
preprocessing is not applied. No extra geometric resampling is introduced. Model
choice must match the acquisition characteristics, including axial sampling.

```bash
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg OMP_NUM_THREADS=2 \
  python -m pyHiM -F /absolute/path/to/dataset -C localize_3d
```

## Main localization table and native coordinates

The primary localization ECSV now appends `spotiflow_probability` to the existing
schema, supplied by traceratops. This is the heatmap score at the detected peak,
not a calibrated biological probability. StarDist/thresholding use NaN; SNR is
not converted to confidence. Existing SNR, skew, object class, flux and other
columns keep their meanings. The chromatin trace schema is unchanged. The updated
traceratops reader/append helper supplies NaN when reading older localization tables.

Spotiflow obtains integer peaks from a probability heatmap, then refines positions
using learned flow vectors converted to Euclidean offsets and aggregated with
probability weights. It is not fitting a Gaussian to the image. The pyHiM
benchmark compared StarDist + Gaussian, Spotiflow + Gaussian, and native
Spotiflow coordinates on the same spots matched across all three methods. These
are controlled rendered-spot results at `zBinning=2` (500 nm axial sampling);
global registration was identical across methods within each condition. This is
not a claim that one model wins on all biological images:

| Photons / background (shared spots) | Method | Median absolute Z error | Median 3D error | 90th percentile 3D error | Median trace PWD RMSE |
|---|---|---:|---:|---:|---:|
| 4,000 / 50 (1,098) | StarDist + Gaussian | 12.2 nm | 14.5 nm | 30.2 nm | 17.5 nm |
|  | Spotiflow + Gaussian | 12.8 nm | 14.7 nm | 33.2 nm | 18.2 nm |
|  | Spotiflow native | 74.5 nm | 76.7 nm | 150.5 nm | 71.4 nm |
| 2,000 / 100 (968) | StarDist + Gaussian | 22.6 nm | 28.7 nm | 61.6 nm | 29.0 nm |
|  | Spotiflow + Gaussian | 23.7 nm | 28.0 nm | 65.2 nm | 31.1 nm |
|  | Spotiflow native | 78.7 nm | 83.2 nm | 183.2 nm | 82.9 nm |

On these conditions, Spotiflow with Gaussian fitting was close to StarDist
with Gaussian fitting. Native Spotiflow skipped an important refinement step:
its median signed Z error was about +36 nm and +46 nm, while both Gaussian
workflows were within 2 nm of zero. At 4,000 / 50, native Spotiflow recovered
the same 97 complete traces as refined Spotiflow, but its median pairwise
distance (PWD) RMSE was nearly four times larger. At 2,000 / 100, both
Spotiflow modes returned 1,023 detections, while 18 fewer native-mode spots
matched within 300 nm; aggregate counts do not prove the candidate sets were
identical. Repeat-displacement spread also increased substantially in native
mode (SD 66.2 vs 12.3 nm and 99.5 vs 29.6 nm, respectively).

For quantitative 3D tracing at this axial sampling, keep the default Gaussian
refinement. Native mode still exports the learned subpixel coordinates and
avoids Gaussian fitting, but the benchmark did not include execution logs, so
the time saved is not quantified. A useful next diagnostic is signed native Z
error against each spot's fractional position between retained Z planes.
Compare on your own images with the same acquisition metadata and downstream
filters; use separate dataset copies because output table names are shared.

By default, `coordinate_mode: "gaussian"` uses the native floating-point detections
as seeds for the existing image-based Gaussian fitting. Big-FISH may retain seeds
for ill-conditioned fits; pyHiM retains seeds for nonfinite or out-of-image results.

To skip Gaussian fitting, add this item inside your existing
`common.segmentedObjects.spotiflow` object (or its barcode label override):

```json
"coordinate_mode": "native"
```

Keep `subpix: true` (the default). Native mode requires a model trained with
subpixel flow prediction, such as `smfish_3d`; incompatible settings raise an error.
The primary table then uses Spotiflow's retained subpixel coordinates directly.
Both modes preserve the table columns, probability scores, quality measurements
(SNR, skew, flux, etc.), measurement-based rejection, Z crop offset and XY export
ordering. Metric sampling uses rounded indices without rounding exported coordinates.
The native audit remains available in both modes. Output metadata records
`coordinate_mode`; the log reports that fitting was skipped and
`gaussian_fitting=0.000s` in native mode. Other processing stages still run.

Use separate dataset copies or output folders to compare the two modes without
overwriting results. Set `coordinate_mode` back to `"gaussian"`, or remove it,
to restore the existing workflow.

For each source image, a `*_spotiflow_native.ecsv` file is written in the localization
`data` folder. It records source image metadata, detection ID, original coordinates,
score, export status and the final main-table `Buid` when exported. Native coordinates
are in the same aligned/subsampled pixel convention as the primary table, with Z
crop offset restored. Detections rejected by measurement constraints remain in this
audit with no UUID and status `measurement_rejected`. The audit is optional for
routine tracing; scores are stored directly in the primary table.

Biological validation, threshold calibration, and native-versus-Gaussian coordinate
comparisons are deferred. Focused software checks verify identities, export and
legacy schema compatibility without making accuracy claims.


## Analyze or filter exported confidence

Update the experimental environment from its lock to obtain the traceratops
confidence tools. The pyHiM exporter also works with an older traceratops factory:
it adds the probability column locally instead of rejecting an otherwise working
installation. The updated traceratops is needed for these CLI options:

```bash
localization_analyzer -L Localizations.ecsv -o quality.png
localization_analyzer -L Localizations.ecsv -o selected.png \
  --spotiflow_probability_min 0.8 --spotiflow_missing drop
trace_filter --input Trace.ecsv --localization_file Localizations.ecsv \
  --spotiflow_probability_min 0.8 --spotiflow_missing keep
printf '%s\n' first.ecsv second.ecsv | localization_merge \
  -o merged.ecsv --spotiflow_probability_min 0.8 --spotiflow_missing keep
```

The threshold is inclusive and disabled by default. `keep` (default) retains
missing/NaN confidence, including StarDist detections; `drop` requires finite
scores meeting the cutoff. Analysis plots add a separate per-barcode confidence
distribution with the cutoff marked. The analyzer also writes filtered localization
ECSV when a cutoff is enabled. Trace filtering preserves the UUID link between
retained trace rows and its saved localization table. SNR and other filters can
still be used independently or together with confidence.


## Runtime messages and timing

Each localization cycle logs ROI, cycle and selected backend before segmentation,
then its elapsed wall time. Spotiflow also reports the model, requested/resolved
device and native detection count. For example:

```text
[localize_3d] ROI=005 cycle=RT26 backend=spotiflow: segmentation started
Spotiflow inference device: cuda
Spotiflow segmentation: model=smfish_3d, requested device=auto, resolved device=cuda
Spotiflow segmentation returned 150 detections
[localize_3d] ROI=005 cycle=RT26 backend=spotiflow: segmentation completed in 12.34 s
```

Segmentation time includes model loading on the first cycle, but excludes
alignment, quality measurements, Gaussian fitting and plotting. Localization
also logs total per-cycle processing time, including those steps and per-image
output, but excluding the final folder-wide table aggregation/write. Failed
segmentation logs elapsed time and re-raises the original error.

StarDist reports whether GPUs are visible to TensorFlow or whether it must use
CPU. GPU-enabled TensorFlow can place individual operations on CPU or GPU;
visibility is not a claim that every operation ran on GPU. Mask segmentation
also logs its selected backend and per-image segmentation time. These messages
use the normal pyHiM logger and appear in the terminal and run log.


### Diagnose time spent outside the detector

Each image now emits a `TIMING` summary with three non-overlapping top-level
wall times: `preprocessing`, `segmentation`, and `postprocessing`. These sum
to `total` (apart from printed rounding). This applies to Spotiflow, StarDist
and thresholding localization. Times are seconds, measured with a monotonic clock.

Preprocessing includes input loading, Z subsampling/reinterpolation, focal-plane
selection/background processing where applicable, registration and setup.
Its substeps are `image_loading`, `z_resampling`,
`plane_selection_and_background`, and `registration`.

Segmentation includes the detector call and model loading on the first image.
Post-processing includes `quality_measurements` (including volume deblending for
StarDist, or point-based local masks/metrics for Spotiflow), `gaussian_fitting`
(including intensity rescaling and fitted-coordinate validation),
`table_construction`, `plotting_and_image_output` (including display intensity
adjustment), and `native_audit_output`. Skipped fitting/plotting stages report
zero. Substeps are contained in their parent phase; do not add them to the
parent again. Parent times also include bookkeeping and logging overhead.

The summary records `detections_measured` to help compare images with different
spot counts. The folder-wide table aggregation/export has its own timing after
all cycles; it is excluded from individual-image totals. Process startup, GPU
bootstrap and folder setup are likewise outside those image totals. In parallel
runs, per-image wall times can overlap and should not be summed as process time.

This instrumentation measures elapsed time and does not change fitting,
segmentation or localization table contents. A 25-second detector call does not
establish which downstream step accounts for a long cycle; use the measured
breakdown before selecting optimizations.
