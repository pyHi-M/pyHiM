# Running Cellpose to create 3D masks for pyHiM

## Integrated Cellpose 3 backend

Install and activate the [default environment](../quick_install.md). Choose a CPU or CUDA variant as described under [Environment](../../contributor/dev_env.md). Follow the [cache setup and model download instructions](../quick_install.md#downloading-and-configuring-ai-models) before running Cellpose, or use `pretrained_model` below to select local weights.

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
| `cellpose.device` | `"cpu"` | `"cpu"`, `"auto"` or `"cuda"`. Select a CUDA environment for GPU; `cuda` errors if unavailable. |

The settings belong inside `common.segmentedObjects`, as in the JSON above.
For a DAPI-only change, put them under `labels.DAPI.segmentedObjects`; that
label-specific object takes precedence over the common values. Do not put
`mask_3d_method` under Spotiflow's `_3Dmethod`: mask segmentation and spot
localization are selected independently. Cellpose 3D does not use a
`flow_threshold` option.

Diameter is in XY pixels and should match your nuclei: a 6 µm nucleus at
0.1 µm/pixel suggests `60.0`. It is not automatically estimated in 3D.
`cellprob_threshold` is a model score threshold, not a calibrated probability.
Anisotropy is computed from `acquisition.pixelSizeZ * acquisition.zBinning /
acquisition.pixelSizeXY`. Use the correct acquisition values for your images.
`_3Dmethod` controls localization, not mask segmentation; use `mask_3d_method`
to switch between `"stardist"` (default) and `"cellpose"`.

The complete [parameter reference](../../reference/infoList_comprehension.md#cellpose-3-mask-parameters)
describes each option. StarDist model settings are used only when selecting StarDist.

### Run mask_3d

From the repository, with its environment active and the model-cache
variable set, use your normal dataset with TIFFs and `parameters.json`. Prepare
alignment results first if needed:

```bash
pyhim -F /absolute/path/to/dataset -C project,register_global
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg OMP_NUM_THREADS=2 \
  python -m pyHiM -F /absolute/path/to/dataset -C mask_3d
```

The example forces CPU for a reproducible headless run. For GPU inference, use
the matching CUDA environment and set `cellpose.device` to `"auto"` or
`"cuda"`; see the [NVIDIA setup guide](../../contributor/dev_env.md).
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

For the older standalone `mask_cellpose.py` workflow, see the [stable Cellpose documentation](https://pyhim.readthedocs.io/en/stable/getting_started/tutorials/cellpose.html). The integrated backend described above is configured through `parameters.json`.
