"""Algorithm boundary for 3D segmentation.

Both entry points return (foreground, labels) in input ZYX coordinates.
Preprocessing, alignment, fitting and file output belong to their callers.
"""

import os

from imageProcessing.segmentMasks import (
    _segment_3d_masks,
    _segment_3d_volumes_by_thresholding,
    _segment_3d_volumes_stardist,
)


class Segmentation3D:
    """Dispatch segmentation while preserving each pipeline's array contract."""

    def segment_masks(self, image_3d, seg_params, label):
        method = seg_params.mask_3d_method
        if method != "stardist":
            raise ValueError(
                f"Unsupported mask_3d_method: {method!r}; expected 'stardist'"
            )
        return self.segment_masks_stardist(image_3d, seg_params, label)

    def segment_masks_stardist(self, image_3d, seg_params, label):
        if seg_params.stardist_basename is not None and os.path.exists(
            seg_params.stardist_basename
        ):
            base_dir = seg_params.stardist_basename
        else:
            base_dir = os.path.join(
                os.path.dirname(os.path.realpath(__file__)),
                os.pardir,
                "stardist_models",
            )

        default_model_name = (
            "DAPI_3D_stardist_17032021_deconvolved"
            if "dapi" in label.lower()
            else "PSF_3D_stardist_20210618_simu_deconvolved_thresh_0_01"
        )

        if seg_params.stardist_network3D is not None and os.path.exists(
            os.path.join(base_dir, seg_params.stardist_network3D)
        ):
            model_name = seg_params.stardist_network3D
        else:
            model_name = default_model_name
        binary, segmented_image_3d = _segment_3d_masks(
            image_3d,
            axis_norm=(0, 1, 2),
            pmin=1,
            pmax=99.8,
            model_dir=base_dir,
            model_name=model_name,
        )

        return binary, segmented_image_3d

    def segment_sources(self, image_3d_aligned, p, parallel_execution=False):

        if p["3Dmethod"] == "stardist":
            return self.segment_sources_stardist(image_3d_aligned, p)
        elif p["3Dmethod"] == "thresholding":
            binary, segmented_image_3d = _segment_3d_volumes_by_thresholding(
                image_3d_aligned,
                threshold_over_std=p["threshold_over_std"],
                sigma=p["sigma"],
                box_size=p["boxSize"],
                area_min=p["area_min"],
                area_max=p["area_max"],
                nlevels=p["nlevels"],
                contrast=p["contrast"],
                deblend_3d=True,
                parallel_execution=parallel_execution,
            )

        else:
            raise ValueError(f"Unsupported 3Dmethod: {p['3Dmethod']!r}")

        return binary, segmented_image_3d

    def segment_sources_stardist(self, image_3d_aligned, p):
        """Return the existing labeled StarDist volume in both tuple entries."""
        binary = _segment_3d_volumes_stardist(
            image_3d_aligned,
            axis_norm=(0, 1, 2),
            model_dir=p["stardist_basename"],
            model_name=p["stardist_network"],
        )
        segmented_image_3d = binary
        return binary, segmented_image_3d
