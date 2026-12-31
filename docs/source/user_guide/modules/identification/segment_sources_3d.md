# localize_3d

*Segments sources in 3D*

## Invoke

Inside the folder with your input data, run:
```shell
pyhim -C localize_3d
```

![localization](../../../_static/from_tuto/localization.png)

## Inputs

|Name shape|Quantity|Mandatory|Description|
|---|---|---|---|
|parameters.json|1|Yes|Parameter file.|
|<image_name>.tif|2..n|Yes|3D images|

## Outputs
|Name shape|Quantity|Description|
|---|---|---|
|3D_segmented_barcode.ecsv|1||

## Available 3D methods

`common.segmentedObjects.3Dmethod` selects the spot detector independently from
`mask_3d_method`:

| `3Dmethod` | Output to pyHiM | Notes |
|---|---|---|
| `stardist` | 3D labeled volume | Default detector; retains the existing quality measurement and Gaussian fitting path. |
| `thresholding` | 3D labeled volume | Existing intensity-based detector and Gaussian fitting path. |
| `spotiflow` | Native point detections with scores | Uses the optional Spotiflow environment; Gaussian fitting is on by default, while `coordinate_mode: "native"` exports learned subpixel coordinates directly. |

The selectable backend is implemented in
{doc}`Segmentation3D </reference/apidoc/imageProcessing>`.
See the [Spotiflow tutorial](../../../getting_started/tutorials/spotiflow.md)
for all `parameters.json` settings, environment choices, output columns and
the measured native-versus-Gaussian comparison.
