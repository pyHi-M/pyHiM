# register_localizations

## Invoke
Inside the folder with your input data, run:
```shell
pyhim -C register_localizations
```

## Inputs

|Name shape|Quantity|Mandatory|Description|
|---|---|---|---|
|parameters.json|1|Yes|Parameter file.|
| `localize_2d/data/localizations_2D_barcode.ecsv` or `localize_3d/data/localizations_3D_barcode.ecsv` | 1 per dimension | Yes | Aggregate localization table. |
| `register_local/data/shifts_block3D.ecsv` | 1 | Yes | Aggregate local shifts. |

See [single-image processing and merging](merge_inputs.md) for per-image inputs.

## Outputs
|Name shape|Quantity|Description|
|---|---|---|
| Input localization ECSV | 1 per processed table | Updated coordinates are saved in place. |
| `*_version_N.ecsv` | 1 per processed table | Backup of the original localization table in the same directory. |

## Relevant options

Parameters to run this script will be read from the ```buildsPWDmatrix``` field of ```parameters.json```.

```
"toleranceDrift": 1 # tolerance drift in pixels. Above this value localizations will not be locally registered
```




outputs images:

- `_registered_barcode_stats.png`
- `_registered_barcode_localizations_ROI*.png`

| statistics of registration                                   | localization map                                             |
| ------------------------------------------------------------ | ------------------------------------------------------------ |
| ![image-20220210221852444](../../../_static/user_guide/image-20220210221852444.png) | ![image-20220210221942291](../../../_static/user_guide/image-20220210221942291.png) |
| ![image-20220210222028835](../../../_static/user_guide/image-20220210222028835.png) | ![image-20220210222006297](../../../_static/user_guide/image-20220210222006297.png) |



*Alignment accuracy*

This provides a map of all barcode localizations in an ROI, colorcoded by the accuracy of localization. Colorbar scale is in pixels.
