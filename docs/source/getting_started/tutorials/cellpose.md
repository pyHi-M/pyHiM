# Running Cellpose to create 3D masks for pyHiM

## Integrated Cellpose 3 backend

Install and activate one of the separate [Python 3.11 Cellpose/Spotiflow environments](../../contributor/cellpose3_spotiflow_environment.md): CPU by default, or `cu118`/`cu128` for the documented NVIDIA stacks. The standard pyHiM environment does not install Cellpose. Follow the [model-cache and first-download instructions](../quick_install.md#optional-cellpose-3-and-spotiflow-environments) to download `nuclei` weights. Cellpose weights are not part of the Python package. Set `CELLPOSE_LOCAL_MODELS_PATH` before starting pyHiM; use `pretrained_model` below to select local weights.

### Configure parameters.json

```json
{
  "common": {
    "segmentedObjects": {
      "mask_3d_method": "cellpose",
      "cellpose": {
        "model_type": "nuclei",
        "pretrained_model": null,
        "diameter": 30.0,
        "cellprob_threshold": 0.0,
        "min_size": 15,
        "batch_size": 1,
        "device": "cpu"
      }
    }
  }
}
```

Merge these keys into your existing file; retain acquisition, alignment,
and other settings. Per-label values under `labels.DAPI.segmentedObjects`
(or `labels.mask.segmentedObjects`) override the common values.
Only `mask_3d_method: "cellpose"` is required to switch backends; all settings
inside `cellpose` are optional and the example shows their defaults. The key
choices are:

| Setting | Default | What to set |
|---|---|---|
| `mask_3d_method` | `"stardist"` | Set to `"cellpose"` under `common.segmentedObjects` to activate Cellpose for `mask_3d`. |
| `cellpose.model_type` | `"nuclei"` | Cellpose 3 built-in model name, for example `"nuclei"` or `"cyto3"`. Used when `pretrained_model` is `null`. |
| `cellpose.pretrained_model` | `null` | Absolute path to a local Cellpose 3 weights file. When set, it takes precedence over `model_type`. |
| `cellpose.diameter` | `30.0` | Expected XY diameter in pixels. Set for your nuclei; it is not estimated automatically. |
| `cellpose.cellprob_threshold` | `0.0` | Finite model score threshold. Lower values retain more foreground; it is not a calibrated probability. |
| `cellpose.min_size` | `15` | Positive minimum object size passed to Cellpose. |
| `cellpose.batch_size` | `1` | Positive inference patch batch size; lower it if memory is constrained. |
| `cellpose.device` | `"cpu"` | `"cpu"`, `"auto"` or `"cuda"`. Select a CUDA lock for GPU; `cuda` errors if unavailable. |

The settings belong inside `common.segmentedObjects`, as in the JSON above.
For a DAPI-only change, put them under `labels.DAPI.segmentedObjects`; that
label-specific object takes precedence over the common values. Do not put
`mask_3d_method` under Spotiflow's `3Dmethod`: mask segmentation and spot
localization are selected independently. Cellpose 3D does not use a
`flow_threshold` option.

Diameter is in XY pixels and should match your nuclei: a 6 µm nucleus at
0.1 µm/pixel suggests `60.0`. It is not automatically estimated in 3D.
`cellprob_threshold` is a model score threshold, not a calibrated probability.
Anisotropy is computed from `acquisition.pixelSizeZ * acquisition.zBinning /
acquisition.pixelSizeXY`. Use the correct acquisition values for your images.
`3Dmethod` controls localization, not mask segmentation; use `mask_3d_method`
to switch between `"stardist"` (default) and `"cellpose"`.

The complete [parameter reference](../../reference/infoList_comprehension.md#cellpose-3-mask-parameters)
describes each option. StarDist model settings are used only when selecting StarDist.

### Run mask_3d

From the experimental checkout, with its environment active and the model-cache
variable set, use your normal dataset with TIFFs and `parameters.json`. Prepare
alignment results first if needed:

```bash
pyhim -F /absolute/path/to/dataset -C project,register_global
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg OMP_NUM_THREADS=2 \
  python -m pyHiM -F /absolute/path/to/dataset -C mask_3d
```

The example forces CPU for a reproducible headless run. For GPU inference, use
the matching CUDA environment and set `cellpose.device` to `"auto"` or
`"cuda"`; see the [NVIDIA setup guide](../../contributor/nvidia_gpu_environment.md).
Existing alignment and Z subsampling are applied before segmentation. Touching
Cellpose instances keep distinct labels.
Outputs retain the normal 3D `*_3Dmasks.npy` arrays, 2D `*_Masks.npy` projections,
and PNG previews in the configured mask folders. Unregistered outputs use
`_unregistered` filenames when alignment is unavailable.

For comparison with StarDist, use separate copies of the input dataset and
alignment results. Set `mask_3d_method` to `"stardist"` in one copy and `"cellpose"`
in the other, keeping acquisition settings identical. Run `mask_3d` on each;
inspect the previews and 3D labels for missed, merged and split nuclei. Tune
Cellpose's diameter first, then its score threshold. Output filenames are shared
between backends, so separate dataset copies prevent overwriting comparison results.

## Legacy standalone script

The workflow below predates the integrated backend and uses a separate
`mask_cellpose.py` script. Its CLI settings and environments differ from the
`parameters.json` settings above.

## Installation

 First, download the [`mask_cellpose.py` script](https://minhaskamal.github.io/DownGit/#/home?url=https://github.com/pyHi-M/pyHiM/blob/development/src/postProcessing/mask_cellpose.py).

full instructions: [GitHub page of cellpose](https://github.com/mouseland/cellpose)

```sh
conda create --name cellpose python=3.8
conda activate cellpose
python -m pip install cellpose
python -m pip install cellpose[gui]
```

## requirements
Before performing the segmentation, you need to apply `project` & `register_global` routines inside the folder containing the images of your masks:
```bash
conda activate pyHiM
pyhim -C project,register_global
```

## Cellpose script for pyHiM

To segment your masks with cellpose in the pyHiM context, you need to run the `mask_cellpose.py` script to:
1. Register your image with the `register_global` shift values.
2. Segment with cellpose.
3. Save segmented masks in the good path and `NPY` format.

### Default segmentation

The parameters are set by default. They were optimized for late embryos but also seem to work well for tissues.

Run this command inside the folder containing the masks with the path of your [downloaded script](https://minhaskamal.github.io/DownGit/#/home?url=https://github.com/pyHi-M/pyHiM/blob/development/src/postProcessing/mask_cellpose.py):
```bash
conda activate cellpose
python3 <path/to/>mask_cellpose.py --input <your_mask_name.tif>
```

The script produce an `NPY` file inside the folder `segmentedObjects/data/`.

```{note}
`segmentedObjects` is the default value of the `mask_3d_folder` parameter.
```

### Personalized segmentation

If you need to optimize new parameters, run the cellpose GUI and note your configuration:

```bash
conda activate cellpose
$ cellpose
```

Cellpose parameters can be changed by providing them as arguments to `mask_cellpose.py`:
```bash
  --cellprob CELLPROB  cellprob threshold. Default = -8.
  --flow FLOW          flow threshold. Default = 10.
  --stitch STITCH      stitch threshold. Default = 0.1.
  --diam DIAM          diameter. Default = 50.
  --model MODEL        pretrained_model to use for running. Default: “cyto”.
```

Example:

```bash
mask_cellpose.py --input scan_001_DAPI_006_ROI_converted_decon_ch00.tif --cellprob -8 --flow 10 --stitch 0.1 --diam 50
```

## CPU or GPU ?

The default mode use the CPU (slower but does not need a GPU!).
The GPU mode can be call by the API or the CLI.
The API works faster but sometimes crashes in small computers with not much memory.
The CLI is more robust to memory requirements.

### CPU

```bash
mask_cellpose.py --input <your_mask_name.tif>
```

### GPU via API

```bash
mask_cellpose.py --input <your_mask_name.tif> --gpu
```

### GPU via CLI

```bash
mask_cellpose.py --input <your_mask_name.tif> --gpu --cli
```

## Continue pyHiM analysis until tracing

After, go back to the pyHiM conda environment and you can run the next routines like this:

```bash
conda activate pyHiM
pyhim -C register_local,localize_3d,filter_localizations,register_localizations,build_traces,build_matrix
```
