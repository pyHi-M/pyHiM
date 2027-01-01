# mask_3d
*Segments masks in 3D*

## Invoke
Inside the folder with your input data, run:
```shell
pyhim -C mask_3d
```

![segmentation](../../../_static/from_tuto/segmentation.png)

## Inputs

|Name shape|Quantity|Mandatory|Description|
|---|---|---|---|
|parameters.json|1|Yes|Parameter file.|
|<image_name>.tif|2..n|Yes|3D images|

## Outputs
|Name shape|Quantity|Description|
|---|---|---|
|*_3Dmasks.npy|2..n||


A 3D mask segmentation produces two outputs saved in the `segmentedObjects` folder:

```
scan_002_mask0_002_ROI_converted_decon_ch01.tif_3Dmasks.png
scan_002_mask0_002_ROI_converted_decon_ch01_3Dmasks.npy
```

The PNG file is a representation of the raw image and the segmented objects.

The NPY file is a 3D labeled numpy array containing the segmented objects. The file name is constructed using the original root filename with the tag `_3Dmasks`.

For the StarDist backend, the supplied network must be a 3D model.

## Relevant options
Most of the parameters are shared with ```mask_2d```, except for the following:

|Name|Option|Description|
|:-:|:-:|:-:|
|stardist_basename| | Folder containing 2D and 3D AI models|
|stardist_network3D| | Name of the 3D network|

## Z sampling

Mask segmentation keeps every `acquisition.zBinning`-th plane and can apply
the global shift before segmenting. When that shift includes Z, the direct
segmentation path rescales it for the binned volume. Mask segmentation does
not use `zProject.zwindows`. For imported masks, set the actual XY and Z
voxel sizes in [build_traces](../building_traces/build_traces.md).

## Cellpose 3 backend

Select `common.segmentedObjects.mask_3d_method: "cellpose"` to use the integrated
Cellpose 3 backend. Choose the CPU environment or a documented CUDA environment
for GPU inference. See the [Cellpose tutorial](../../../getting_started/tutorials/cellpose.md)
for the full `parameters.json` example, model cache, weights download, device
selection and execution commands. All options are listed in the
[parameter reference](../../../reference/infoList_comprehension.md#cellpose-3-mask-parameters).
StarDist remains the default backend. The [environment guide](../../../contributor/dev_env.md) describes CPU and GPU setup.
