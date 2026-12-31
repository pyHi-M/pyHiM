# Use case diagrams

## High-level

![diagram of high-level](../_static/diagrams/diag_high-level.png)


## Preprocessing

![diagram of preprocessing](../_static/diagrams/diag_preprocessing.png)

## Identification

![diagram of identification](../_static/diagrams/diag_identification.png)

## 3D backend architecture

The use-case diagram above groups mask segmentation and spot localization under
identification. The implementation uses one dispatcher for the selectable 3D
algorithms while each pipeline keeps ownership of its preprocessing, measurement
and output steps:

```text
pyHiM CLI
  ├─ mask_3d ─────── Mask3D ─────── Segmentation3D.segment_masks
  │                                  ├─ StarDist (default)
  │                                  └─ Cellpose 3
  └─ localize_3d ─── Localize3D ─── Segmentation3D.segment_sources
                                     ├─ StarDist (default)
                                     ├─ thresholding
                                     └─ Spotiflow -> point measurements
                                                       ├─ Gaussian refinement (default)
                                                       └─ native subpixel coordinates
```

The mask selector is `common.segmentedObjects.mask_3d_method`; the spot
detector selector is `common.segmentedObjects.3Dmethod`. They are independent
and can also be overridden for individual labels. `Segmentation3D` returns the
volume contract expected by the existing StarDist/thresholding pipelines and a
`PointDetections3D` result for Spotiflow, preserving detector scores and point
identity through measurement and table output. The implementation is documented
in the {doc}`3D segmentation dispatcher API <apidoc/imageProcessing>`.

On Linux CLI runs that select a CUDA PyTorch backend, `pyHiM.main` reads the
effective backend settings before importing TensorFlow-dependent modules and
calls `core.gpu_runtime` to prepare bundled CUDA libraries. CPU runs and
StarDist-only runs skip this startup path. The Python API does not restart the
calling process. See the {doc}`GPU runtime API <apidoc/core>`
and [NVIDIA setup guide](../contributor/nvidia_gpu_environment.md).

## Matching

![diagram of matching](../_static/diagrams/diag_matching.png)


## Postprocessing

![diagram of postprocessing](../_static/diagrams/diag_postprocessing.png)


## Visualization

![diagram of visualization](../_static/diagrams/diag_visualization.png)
