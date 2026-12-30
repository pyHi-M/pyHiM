
# register_local

*Aligns fiducials in 3D.*

## Invoke

Inside the folder with your input data, run:
```shell
pyhim -C register_local
```

![align_3d](../../../_static/from_tuto/align_3d.png)

## Inputs

|Name shape|Quantity|Mandatory|Description|
|---|---|---|---|
|parameters.json|1|Yes|Parameter file.|
|<image_name>.tif|2..n|Yes|Images to align in 3D containing a fiducial signal.|
|`<outputFile>.json`|1|Yes|Global shifts written by `register_global` in the configured global registration folder's `data` directory.|

## Outputs

|Name shape|Quantity|Description|
|---|---|---|
|`<outputFile>_block3D.ecsv`|1|Per-block shifts and alignment quality, written to the configured local registration folder's `data` directory.|

## Relevant options

To run, the value for ```localAlignment``` key should be ```block3D```. The other parameters are shared with ```register_global```.

## Description

None of the methods above take into account the drift of the sample in the z-plane. While this is typically very small given the good performance of autofocus, it could be an issue in some instances. This is the slowest but most performant alignment method in the stack.

**Step by step**

The following steps are implemented:
- Iterates over reference fiducials available for each ROI
- Iterates over all cycles for a given ROI
- Loads 3D reference fiducial image on the current imaging cycle
- Re-aligns each 3D fiducial image with the global shift for its ROI and cycle. Run `register_global` before `register_local`. Local registration stops if a required shift is missing.
- Breaks 3D images for both reference and cycle _fiducials in blocks (defined by `blockSizeXY`)
- Cross-correlates each block to get an XYZ shift. This provides a 3D local drift correction for each block
- Stores shifts in output Table that contains values for each block (columns shift_z, shift_x and shift_y).
- Stores quality of image superposition based on the normalized root mean square matrix for each block in output Table (columns quality_xy, quality_zy, quality_zx).

## Z sampling

Local registration keeps every `acquisition.zBinning`-th plane in both
the reference and target. The global Z shift is divided by that factor when
applied to the binned stack. Local registration aligns XY blocks through the
binned depth and does not use the localization focus window.
