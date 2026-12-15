"""Algorithm boundary for 3D segmentation.

Mask algorithms return (foreground, labels) in input ZYX coordinates.
Source algorithms return volumes or PointDetections3D with native ZYX points.
Preprocessing, alignment, fitting and file output belong to their callers.
"""

import os
from dataclasses import dataclass
from importlib.metadata import version

import numpy as np

from core.pyhim_logging import print_log
from imageProcessing.segmentMasks import (
    _segment_3d_masks,
    _segment_3d_volumes_by_thresholding,
    _segment_3d_volumes_stardist,
)


def resolve_torch_device(requested):
    """Resolve an NVIDIA device without silently ignoring explicit GPU requests."""
    if requested not in ("cpu", "auto", "cuda"):
        raise ValueError("device must be cpu, auto, or cuda")
    if requested == "cpu":
        return "cpu"
    import torch

    available = torch.cuda.is_available()
    if requested == "cuda" and not available:
        raise RuntimeError(
            "CUDA requested but unavailable; check the GPU environment, NVIDIA driver and CUDA_VISIBLE_DEVICES"
        )
    return "cuda" if available else "cpu"


def log_stardist_device():
    """Report enabled TensorFlow devices, without initializing logical devices."""
    import tensorflow as tf

    visible = tf.config.get_visible_devices("GPU")
    if visible:
        names = ", ".join(device.name for device in visible)
        print_log(
            f"StarDist inference: TensorFlow GPU enabled ({names}); individual operations follow TensorFlow placement"
        )
    else:
        print_log("StarDist inference device: CPU (no GPU visible to TensorFlow)")


def spotiflow_coordinate_mode(options):
    """Validate the estimator choice independently of model loading."""
    mode = options.get("coordinate_mode", "gaussian")
    if mode not in ("gaussian", "native"):
        raise ValueError("spotiflow.coordinate_mode must be gaussian or native")
    if mode == "native" and options.get("subpix", True) is not True:
        raise ValueError("spotiflow.coordinate_mode=native requires subpix=true")
    return mode


@dataclass
class PointDetections3D:
    """Model-native ZYX coordinates and aligned confidence values."""

    points: np.ndarray
    probabilities: np.ndarray


class Segmentation3D:
    """Dispatch segmentation while preserving each pipeline's array contract."""

    def __init__(self):
        self._cellpose_models = {}
        self._spotiflow_models = {}

    def segment_masks(self, image_3d, seg_params, label, acq_params=None):
        method = seg_params.mask_3d_method
        if method == "cellpose":
            return self.segment_masks_cellpose(image_3d, seg_params, acq_params)
        if method != "stardist":
            raise ValueError(
                f"Unsupported mask_3d_method: {method!r}; expected 'stardist' or 'cellpose'"
            )
        return self.segment_masks_stardist(image_3d, seg_params, label)

    def segment_masks_stardist(self, image_3d, seg_params, label):
        log_stardist_device()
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

        if p["3Dmethod"] == "spotiflow":
            return self.segment_sources_spotiflow(
                image_3d_aligned, p.get("spotiflow", {})
            )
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
        log_stardist_device()
        binary = _segment_3d_volumes_stardist(
            image_3d_aligned,
            axis_norm=(0, 1, 2),
            model_dir=p["stardist_basename"],
            model_name=p["stardist_network"],
        )
        segmented_image_3d = binary
        return binary, segmented_image_3d

    def segment_masks_cellpose(self, image_3d, seg_params, acq_params):
        """Segment a grayscale ZYX volume with Cellpose 3 on the selected device."""
        if acq_params is None:
            raise ValueError(
                "Cellpose requires acquisition parameters for voxel spacing"
            )
        image = np.asarray(image_3d)
        if image.ndim != 3 or min(image.shape) < 2 or not np.isfinite(image).all():
            raise ValueError("Cellpose requires a finite ZYX volume with axes >= 2")
        spacing = (acq_params.pixelSizeZ, acq_params.pixelSizeXY, acq_params.zBinning)
        if not all(np.isfinite(v) and v > 0 for v in spacing):
            raise ValueError(
                "Cellpose requires positive finite voxel spacing and zBinning"
            )
        defaults = dict(
            model_type="nuclei",
            pretrained_model=None,
            diameter=30.0,
            cellprob_threshold=0.0,
            min_size=15,
            batch_size=1,
            device="cpu",
        )
        options = seg_params.cellpose
        if not isinstance(options, dict) or set(options) - set(defaults):
            raise ValueError("Invalid or unknown cellpose settings")
        settings = {**defaults, **options}
        device = resolve_torch_device(settings["device"])
        print_log(f"Cellpose inference device: {device}")
        for name in ("diameter", "min_size", "batch_size"):
            value = settings[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not np.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"cellpose.{name} must be positive and finite")
        for name in ("min_size", "batch_size"):
            if int(settings[name]) != settings[name]:
                raise ValueError(f"cellpose.{name} must be an integer")
        if not isinstance(
            settings["cellprob_threshold"], (int, float)
        ) or not np.isfinite(settings["cellprob_threshold"]):
            raise ValueError("cellpose.cellprob_threshold must be finite")
        try:
            from cellpose import models
        except ImportError as exc:
            raise ImportError(
                "Install the pyHiM Cellpose 3 environment to select cellpose"
            ) from exc
        if version("cellpose").split(".")[0] != "3":
            raise ValueError("mask_3d requires Cellpose 3")
        weights = settings["pretrained_model"]
        model_type = settings["model_type"]
        if weights is not None:
            weights = os.path.abspath(os.path.expanduser(weights))
            if not os.path.isfile(weights):
                raise FileNotFoundError(f"Cellpose weights not found: {weights}")
        elif model_type not in models.MODEL_NAMES:
            raise ValueError(f"Unknown Cellpose model_type: {model_type!r}")
        key = (weights, model_type, device)
        if key not in self._cellpose_models:
            self._cellpose_models[key] = models.CellposeModel(
                gpu=device == "cuda",
                pretrained_model=weights if weights else False,
                model_type=None if weights else model_type,
            )
        model = self._cellpose_models[key]
        labels, _, _ = model.eval(
            image,
            channels=[0, 0],
            z_axis=0,
            channel_axis=None,
            do_3D=True,
            anisotropy=spacing[0] * spacing[2] / spacing[1],
            diameter=settings["diameter"],
            normalize=True,
            cellprob_threshold=settings["cellprob_threshold"],
            min_size=int(settings["min_size"]),
            batch_size=int(settings["batch_size"]),
        )
        labels = np.asarray(labels)
        if (
            labels.shape != image.shape
            or not np.issubdtype(labels.dtype, np.integer)
            or np.any(labels < 0)
            or np.max(labels) > np.iinfo(np.int32).max
        ):
            raise ValueError("Cellpose returned invalid instance labels")
        labels = labels.astype(np.int32)
        return (labels > 0).astype(np.int32), labels

    def segment_sources_spotiflow(self, image, options):
        """Detect spots without manufacturing instance masks or moving centroids."""
        defaults = dict(
            model="smfish_3d",
            model_path=None,
            prob_thresh=None,
            min_distance=1,
            subpix=True,
            device="cpu",
            max_tile_size=None,
        )
        if not isinstance(options, dict) or set(options) - (
            set(defaults) | {"window_radius", "coordinate_mode"}
        ):
            raise ValueError("Invalid or unknown spotiflow settings")
        coordinate_mode = spotiflow_coordinate_mode(options)
        settings = {
            **defaults,
            **{
                k: v
                for k, v in options.items()
                if k not in ("window_radius", "coordinate_mode")
            },
        }
        image = np.asarray(image)
        if image.ndim != 3 or min(image.shape) < 2 or not np.isfinite(image).all():
            raise ValueError("Spotiflow requires a finite 3D ZYX volume")
        settings["device"] = resolve_torch_device(settings["device"])
        print_log(f"Spotiflow inference device: {settings['device']}")
        threshold = settings["prob_thresh"]
        if threshold is not None and (
            isinstance(threshold, bool)
            or not isinstance(threshold, (float, int))
            or not np.isfinite(threshold)
            or not 0 <= threshold <= 1
        ):
            raise ValueError("spotiflow.prob_thresh must be null or between 0 and 1")
        for name in ("min_distance", "max_tile_size"):
            value = settings[name]
            if value is None and name == "max_tile_size":
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"spotiflow.{name} must be a positive integer")
        if not isinstance(settings["subpix"], bool):
            raise ValueError("spotiflow.subpix must be boolean")
        from spotiflow.model import Spotiflow

        path = settings.pop("model_path")
        name = settings.pop("model")
        print_log(
            f"Spotiflow segmentation: model={path or name}, requested device={options.get('device', 'cpu')}, resolved device={settings['device']}"
        )
        if path is not None:
            path = os.path.abspath(os.path.expanduser(path))
            if not os.path.isdir(path):
                raise FileNotFoundError(f"Spotiflow model folder not found: {path}")
        key = (name, path, settings["device"])
        if key not in self._spotiflow_models:
            model = (
                Spotiflow.from_folder(path, map_location=settings["device"])
                if path
                else Spotiflow.from_pretrained(name, map_location=settings["device"])
            )
            if (
                not model.config.is_3d
                or model.config.in_channels != 1
                or model.config.out_channels != 1
            ):
                raise ValueError(
                    "Spotiflow model must be 3D with one input and output channel"
                )
            self._spotiflow_models[key] = model
        if (
            coordinate_mode == "native"
            and not self._spotiflow_models[key].config.compute_flow
        ):
            raise ValueError(
                "Native coordinates require a Spotiflow model with subpixel flow prediction"
            )
        settings["prob_thresh"] = None if threshold is None else float(threshold)
        points, details = self._spotiflow_models[key].predict(
            image, verbose=False, **settings
        )
        points = np.asarray(points, dtype=float)
        if points.size == 0:
            points = np.empty((0, 3), dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Spotiflow must return an N by 3 ZYX coordinate array")
        probabilities = np.asarray(details.prob, dtype=float).reshape(-1)
        if (
            len(points) != len(probabilities)
            or not np.isfinite(points).all()
            or not np.isfinite(probabilities).all()
            or np.any((probabilities < 0) | (probabilities > 1))
        ):
            raise ValueError(
                "Spotiflow returned invalid coordinates or confidence scores"
            )
        print_log(f"Spotiflow segmentation returned {len(points)} detections")
        return PointDetections3D(points, probabilities)
