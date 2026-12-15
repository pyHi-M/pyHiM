# Parameters file

*All pyHiM parameters are gathered in a single configuration file called `parameters.json`.*

This file can be edited [manually](#manually) or using a [graphical user interface](#graphical-user-interface).

You can find a global description of each parameter in the [reference guide](../../reference/infoList_comprehension.md).

## Manually

- Copy an `parameters.json` file in the folder where you want to run `pyHiM`.

```{note}
A typical example can be find on [GitHub <img src="../../_static/getting_started/Download-Icon.png" width="50"/>](https://github.com/pyHi-M/pyHiM/blob/development/src/toolbox/parameter_file/parameters.json)
```

- With a text editor, update the relevant parameters. For example, the  name of the `referenceFiducial` needs to be changed according to your experiment settings.

- The `common` section defines the default parameters for each label. For each label, you can personalize the value of a parameter by  indicating its new value in the `label` section.

**Example:** The Z projection will be done by Maximum Intensity Projection (`MIP`) for all labels except for the barcode images, which will use the `sum` method:

```json
    "common": {
        "zProject": {
            "zProjectOption": "MIP",
            "..."
        },
        "..."
    },
    "labels": {
        "barcode": {
            "zProject": {
                "zProjectOption": "sum",
            }
        },
        "..."
    }
```

## Cellpose 3 mask segmentation

The integrated backend requires the
[Cellpose environment and weights setup](../quick_install.md#optional-cellpose-3-environment-and-model-cache).
Edit `parameters.json` manually to add the following:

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
inside `cellpose` are optional and the example shows their defaults.

Diameter is in XY pixels and should match your nuclei: a 6 µm nucleus at
0.1 µm/pixel suggests `60.0`. It is not automatically estimated in 3D.
`cellprob_threshold` is a model score threshold, not a calibrated probability.
Anisotropy is computed from `acquisition.pixelSizeZ * acquisition.zBinning /
acquisition.pixelSizeXY`. Use the correct acquisition values for your images.
`3Dmethod` controls localization, not mask segmentation; use `mask_3d_method`
to switch between `"stardist"` (default) and `"cellpose"`.

See the [parameter reference](../../reference/infoList_comprehension.md#cellpose-3-mask-parameters)
for every setting, and the [Cellpose tutorial](cellpose.md) for running `mask_3d`.

## Graphical user interface

You can also create and modify `parameters.json` with an interface. In the folder where your data are saved, launch the editor:

```sh
pyhim_parameters
```

Indicate your parameters and click on `Save settings`. An `parameters.json` file will be created inside your folder with the modified parameters.

```{note}
If you have modified an existing `parameters.json`, a copy of the previous version will be saved in the file named `parameters_preversion.json`.
```

![Screenshot of "standard settings" window](../../_static/standard_settings.png)

## Spotiflow coordinate estimator

For `localize_3d`, merge the following into `common.segmentedObjects` (or its
barcode label override), preserving your other settings:

```json
{
  "3Dmethod": "spotiflow",
  "spotiflow": {
    "coordinate_mode": "native",
    "subpix": true
  }
}
```

`coordinate_mode` defaults to `"gaussian"`. Native mode skips Gaussian fitting
and exports Spotiflow subpixel coordinates while retaining quality measurements
and all localization table columns. See the [Spotiflow tutorial](spotiflow.md)
for model requirements, full options and comparisons.
