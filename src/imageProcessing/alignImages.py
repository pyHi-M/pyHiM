#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Apr  5 09:22:18 2020

@author: marcnol

Sets of functions that do alignment of 2D fiducial images. It also contains
code to apply these alignments to other channels (masks/ barcodes)

For the time being alignment is purely based on optimized sub-pixed accuracy
image cross correlation

"""

# =============================================================================
# IMPORTS
# =============================================================================

import glob
import math
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.stats import SigmaClip
from astropy.table import Table
from numpy import linalg as LA
from photutils.background import Background2D, MedianBackground
from scipy.ndimage import shift as shift_image
from skimage import exposure, measure
from skimage.exposure import match_histograms
from skimage.metrics import mean_squared_error, normalized_root_mse
from skimage.metrics import structural_similarity as ssim
from skimage.registration import phase_cross_correlation
from skimage.util.shape import view_as_blocks
from tqdm import trange
from tqdm.auto import tqdm

from core.dask_cluster import try_get_client
from core.data_file import (
    BlockAlignmentFile,
    EcsvFile,
    EqualizationHistogramsFile,
    JsonFile,
    NpyFile,
    RefDiff3DSlicesFile,
    RefDiffFile,
)
from core.data_manager import load_json
from core.parameters import ProjectionParams, RegistrationParams
from core.pyhim_logging import print_log
from imageProcessing.imageProcessing import (
    Image,
    image_adjust,
    reassemble_3d_image,
    scatter_3d_image,
)
from imageProcessing.makeProjections import Feature, Project


def preprocess_2d_img(img, background_sigma):
    # Normalises images
    norm_img = img / img.max()
    # removes inhomogeneous background
    return remove_inhomogeneous_background(norm_img, background_sigma)


def project_3d_image(img, projection_params: Optional[ProjectionParams]):
    """Builds a 2D projection from a 3D image.

    Parameters
    ----------
    img : numpy.ndarray
        Input 3D image (z, y, x).
    projection_params : ProjectionParams or None
        Projection settings. If None, falls back to max projection.

    Returns
    -------
    numpy.ndarray
        The projected 2D image.
    """
    if projection_params is None:
        return np.max(img, axis=0)

    projector = Project(projection_params)
    if projection_params.mode == "laplacian":
        img_projected, _ = projector._projection_laplacian(img)
        return img_projected

    img_reduce = projector.precise_z_planes(img, projection_params.mode)
    return projector.projection_2d(img_reduce)


def estimate_background_threshold(img):
    """Estimates a robust background threshold from image intensities.

    Parameters
    ----------
    img : numpy.ndarray
        Input image from which to estimate a background-like threshold.

    Returns
    -------
    float
        Intensity threshold above background based on median and MAD.
    """
    flattened = img[np.isfinite(img)]
    if flattened.size == 0:
        return 0
    median = np.median(flattened)
    mad = np.median(np.abs(flattened - median))
    if mad == 0:
        std = np.std(flattened)
        return median + 2 * std
    return median + 3 * 1.4826 * mad


def signal_fraction_above_threshold(img_slice, threshold):
    """Computes the fraction of pixels above a threshold in a slice.

    Parameters
    ----------
    img_slice : numpy.ndarray
        Slice volume to evaluate.
    threshold : float
        Intensity threshold used to define signal pixels.

    Returns
    -------
    float
        Fraction of pixels above threshold.
    """
    if img_slice.size == 0:
        return 0.0
    return np.count_nonzero(img_slice > threshold) / img_slice.size


def slice_has_signal(img_slice, threshold, min_fraction):
    """Checks whether a slice contains enough non-background signal.

    Parameters
    ----------
    img_slice : numpy.ndarray
        Slice volume to evaluate.
    threshold : float
        Background threshold.
    min_fraction : float
        Minimum fraction of pixels that must be above threshold.

    Returns
    -------
    tuple[bool, float]
        (is_valid, fraction_above_threshold).
    """
    fraction = signal_fraction_above_threshold(img_slice, threshold)
    return fraction >= min_fraction, fraction


def _split_axis_slices(axis_size, slice_size):
    """Splits an axis into approximately equal slices.

    Parameters
    ----------
    axis_size : int
        Size of the axis to split.
    slice_size : int
        Target size for each slice.

    Returns
    -------
    list[slice]
        Slice objects partitioning the axis.
    """
    if slice_size <= 0:
        return [slice(0, axis_size)]
    number_slices = max(1, axis_size // slice_size)
    number_slices = min(number_slices, axis_size)
    indices = np.array_split(np.arange(axis_size), number_slices)
    return [slice(idx[0], idx[-1] + 1) for idx in indices if idx.size > 0]


def _filter_outlier_shifts(shifts):
    """Removes outlier shifts with modified z-score based on MAD.

    Parameters
    ----------
    shifts : list[float] | np.ndarray
        Candidate shift estimates.

    Returns
    -------
    numpy.ndarray
        Filtered shift values.
    """
    if len(shifts) < 3:
        return np.asarray(shifts)
    shifts = np.asarray(shifts)
    median = np.median(shifts)
    mad = np.median(np.abs(shifts - median))
    if mad == 0:
        return shifts
    modified_z_score = 0.6745 * (shifts - median) / mad
    return shifts[np.abs(modified_z_score) <= 3.5]


def _estimate_z_shift_from_axis_slices(
    ref_img,
    target_img,
    axis,
    slices,
    ref_threshold,
    target_threshold,
    min_signal_fraction,
    upsample_factor,
):
    """Estimates Z shifts from slices taken along one spatial axis.

    Parameters
    ----------
    ref_img : numpy.ndarray
        Reference 3D image in (z, y, x) order.
    target_img : numpy.ndarray
        Target 3D image in (z, y, x) order.
    axis : int
        Spatial axis used to define slices (1 for y, 2 for x).
    slices : list[slice]
        Slice intervals along the requested axis.
    ref_threshold : float
        Background threshold for reference image.
    target_threshold : float
        Background threshold for target image.
    min_signal_fraction : float
        Minimum fraction of signal pixels required to keep a slice.
    upsample_factor : int
        Subpixel upsampling factor for phase cross-correlation.

    Returns
    -------
    tuple[list[float], dict]
        Candidate z-shifts and diagnostics for signal fractions/accepted slices.
    """
    z_shifts = []
    ref_fractions = []
    target_fractions = []
    accepted_slices = 0

    for current_slice in slices:
        if axis == 2:
            ref_slice = ref_img[:, :, current_slice]
            target_slice = target_img[:, :, current_slice]
            ref_proj = np.sum(ref_slice, axis=2)
            target_proj = np.sum(target_slice, axis=2)
        elif axis == 1:
            ref_slice = ref_img[:, current_slice, :]
            target_slice = target_img[:, current_slice, :]
            ref_proj = np.sum(ref_slice, axis=1)
            target_proj = np.sum(target_slice, axis=1)
        else:
            raise ValueError(f"Unsupported axis for z-shift slicing: {axis}")

        ref_ok, ref_fraction = slice_has_signal(
            ref_slice, ref_threshold, min_signal_fraction
        )
        target_ok, target_fraction = slice_has_signal(
            target_slice, target_threshold, min_signal_fraction
        )
        ref_fractions.append(ref_fraction)
        target_fractions.append(target_fraction)

        if not (ref_ok and target_ok):
            continue

        accepted_slices += 1
        shift, _, _ = phase_cross_correlation(
            ref_proj, target_proj, upsample_factor=upsample_factor
        )
        z_shifts.append(float(shift[0]))

    diagnostics = {
        "axis": axis,
        "total_slices": len(slices),
        "accepted_slices": accepted_slices,
        "ref_fraction_min": float(np.min(ref_fractions)) if ref_fractions else 0.0,
        "ref_fraction_median": (
            float(np.median(ref_fractions)) if ref_fractions else 0.0
        ),
        "ref_fraction_max": float(np.max(ref_fractions)) if ref_fractions else 0.0,
        "target_fraction_min": (
            float(np.min(target_fractions)) if target_fractions else 0.0
        ),
        "target_fraction_median": (
            float(np.median(target_fractions)) if target_fractions else 0.0
        ),
        "target_fraction_max": (
            float(np.max(target_fractions)) if target_fractions else 0.0
        ),
    }
    return z_shifts, diagnostics


def compute_global_z_shift_from_slices(
    ref_img,
    target_img,
    slice_size,
    min_signal_fraction=0.01,
    upsample_factor=100,
    auto_relax=True,
):
    """Computes a robust global z-shift from x/y slice polling.

    The function generates slices along x and y, keeps slices with enough
    non-background signal in both reference and target, computes per-slice
    z-shifts by phase correlation, removes outliers (MAD-based), and returns
    the mean of the filtered estimates.

    Parameters
    ----------
    ref_img : numpy.ndarray
        Reference 3D image in (z, y, x) order.
    target_img : numpy.ndarray
        Target 3D image in (z, y, x) order (already xy-aligned).
    slice_size : int
        Target width for x/y slicing before z-shift polling.
    min_signal_fraction : float, optional
        Minimum fraction of above-background pixels to accept a slice.
    upsample_factor : int, optional
        Subpixel upsampling factor for phase correlation.
    auto_relax : bool, optional
        If True, progressively relaxes min_signal_fraction when no valid slices exist.

    Returns
    -------
    tuple[float, int, int, dict]
        (global_z_shift, total_candidate_shifts, used_shifts_after_filter, diagnostics).
    """
    ref_threshold = estimate_background_threshold(ref_img)
    target_threshold = estimate_background_threshold(target_img)

    x_slices = _split_axis_slices(ref_img.shape[2], slice_size)
    y_slices = _split_axis_slices(ref_img.shape[1], slice_size)

    fraction_schedule = [float(min_signal_fraction)]
    if auto_relax:
        fraction_schedule += [
            max(0.001, min_signal_fraction / 2),
            max(0.001, min_signal_fraction / 5),
            0.001,
        ]
    # keep unique order
    fraction_schedule = list(dict.fromkeys(fraction_schedule))

    diagnostics = {
        "ref_threshold": float(ref_threshold),
        "target_threshold": float(target_threshold),
        "x_total_slices": len(x_slices),
        "y_total_slices": len(y_slices),
        "attempts": [],
    }

    z_shifts = []
    for candidate_fraction in fraction_schedule:
        x_shifts, x_diag = _estimate_z_shift_from_axis_slices(
            ref_img,
            target_img,
            axis=2,
            slices=x_slices,
            ref_threshold=ref_threshold,
            target_threshold=target_threshold,
            min_signal_fraction=candidate_fraction,
            upsample_factor=upsample_factor,
        )
        y_shifts, y_diag = _estimate_z_shift_from_axis_slices(
            ref_img,
            target_img,
            axis=1,
            slices=y_slices,
            ref_threshold=ref_threshold,
            target_threshold=target_threshold,
            min_signal_fraction=candidate_fraction,
            upsample_factor=upsample_factor,
        )
        z_shifts = x_shifts + y_shifts
        diagnostics["attempts"].append(
            {
                "min_signal_fraction": float(candidate_fraction),
                "accepted_x": x_diag["accepted_slices"],
                "accepted_y": y_diag["accepted_slices"],
                "x_ref_fraction_median": x_diag["ref_fraction_median"],
                "x_target_fraction_median": x_diag["target_fraction_median"],
                "y_ref_fraction_median": y_diag["ref_fraction_median"],
                "y_target_fraction_median": y_diag["target_fraction_median"],
            }
        )
        if z_shifts:
            diagnostics["selected_min_signal_fraction"] = float(candidate_fraction)
            break

    if not z_shifts:
        diagnostics["selected_min_signal_fraction"] = float(fraction_schedule[-1])
        print_log(
            "$ No valid slices found for Z alignment; defaulting Z shift to 0. "
            f"Thresholds ref/target={ref_threshold:.4g}/{target_threshold:.4g}; "
            f"slice fractions medians (last try) x={diagnostics['attempts'][-1]['x_ref_fraction_median']:.4f}/"
            f"{diagnostics['attempts'][-1]['x_target_fraction_median']:.4f}, "
            f"y={diagnostics['attempts'][-1]['y_ref_fraction_median']:.4f}/"
            f"{diagnostics['attempts'][-1]['y_target_fraction_median']:.4f}.",
            status="WARN",
        )
        return 0.0, 0, 0, diagnostics

    filtered_shifts = _filter_outlier_shifts(z_shifts)
    if len(filtered_shifts) == 0:
        filtered_shifts = np.asarray(z_shifts)

    return (
        float(np.mean(filtered_shifts)),
        len(z_shifts),
        len(filtered_shifts),
        diagnostics,
    )


class RegisterGlobal(Feature):
    def __init__(
        self,
        params: RegistrationParams,
        projection_params: Optional[ProjectionParams] = None,
    ):
        super().__init__(params)
        self.projection_params = projection_params
        self.npy_labels = []
        self.required_ref = {
            "data_type": "tif",
            "label_part": params.referenceFiducial,
            "label": "fiducial",
        }
        self.tif_labels = ["fiducial"]
        self.out_folder = self.params.register_global_folder
        self.name = "RegisterGlobal"

    def run(self, raw_3d_img, reference_3d_img):
        """Computes global registration against the reference fiducial stack.

        Parameters
        ----------
        raw_3d_img : numpy.ndarray
            Target fiducial image stack in (z, y, x).
        reference_3d_img : numpy.ndarray
            Reference fiducial image stack in (z, y, x).

        Returns
        -------
        tuple[list, dict]
            Data files to save and metadata to merge in final outputs.
        """
        if raw_3d_img.shape != reference_3d_img.shape:
            raise ValueError(
                "Reference and target fiducial images must have identical shapes. "
                f"Got target={raw_3d_img.shape}, reference={reference_3d_img.shape}."
            )
        results_to_save = []
        raw_2d_img = project_3d_image(raw_3d_img, self.projection_params)
        reference_2d_img = project_3d_image(reference_3d_img, self.projection_params)
        preprocessed_img = preprocess_2d_img(raw_2d_img, self.params.background_sigma)
        preprocessed_ref = preprocess_2d_img(
            reference_2d_img, self.params.background_sigma
        )

        if self.params.alignByBlock:
            (
                preprocessed_ref,
                preprocessed_img,
                shift_xy,
                diffphase,
                relative_shifts,
                rms_image,
                contour,
            ) = compute_shift_by_block(
                preprocessed_ref,
                preprocessed_img,
                self.params.blockSize,
                self.params.tolerance,
            )

            results_to_save.append(
                BlockAlignmentFile(relative_shifts, rms_image, contour)
            )

            # saves mask of valid regions with a correction within the tolerance
            results_to_save.append(NpyFile(rms_image, "_rmsBlockMap"))
            results_to_save.append(NpyFile(relative_shifts, "_errorAlignmentBlockMap"))
        else:
            shift, diffphase, i_histogram, lower_threshold = compute_global_shift(
                preprocessed_ref,
                preprocessed_img,
                self.params.lower_threshold,
                self.params.higher_threshold,
            )

            results_to_save.append(
                EqualizationHistogramsFile(i_histogram, lower_threshold)
            )

        if not self.params.alignByBlock:
            shift_xy = shift

        shift = np.array([0.0, shift_xy[0], shift_xy[1]])
        if self.params.globalAlignment == "3D":
            target_xy_aligned = apply_xy_shift_3d_images(
                raw_3d_img, shift_xy, parallel_execution=False
            )
            z_shift, total_slices, used_slices, z_diag = (
                compute_global_z_shift_from_slices(
                    reference_3d_img,
                    target_xy_aligned,
                    slice_size=self.params.sliceSize,
                    min_signal_fraction=self.params.zMinSignalFraction,
                    upsample_factor=100,
                    auto_relax=self.params.zMinSignalFractionAuto,
                )
            )
            selected_fraction = z_diag.get(
                "selected_min_signal_fraction", self.params.zMinSignalFraction
            )
            print_log(
                "$ Z-shift polling: "
                f"{used_slices}/{total_slices} valid slices after outlier filtering; "
                f"minSignalFraction used={selected_fraction:.4f}; "
                f"background thresholds ref/target={z_diag['ref_threshold']:.4g}/{z_diag['target_threshold']:.4g}."
            )
            shift = np.array([z_shift, shift_xy[0], shift_xy[1]])
            print_log(
                "$ Global 3D shift estimated (z, x, y): "
                f"({shift[0]:.4f}, {shift[1]:.4f}, {shift[2]:.4f})"
            )

        shifted_img = shift_image(preprocessed_img, shift_xy)
        error = calcul_error(shifted_img, preprocessed_ref)
        # thresholds corrected images for better display and saves
        preprocessed_ref[preprocessed_ref < 0] = 0
        preprocessed_img[preprocessed_img < 0] = 0
        results_to_save.append(
            RefDiffFile(
                preprocessed_ref,
                shifted_img,
                preprocessed_img,
                reference_cycle=self.params.referenceFiducial,
            )
        )
        if self.params.globalAlignment == "3D":
            shifted_target_3d = shift_image(raw_3d_img.astype(float), shift)
            results_to_save.append(
                RefDiff3DSlicesFile(
                    reference_3d_img,
                    raw_3d_img,
                    shifted_target_3d,
                    reference_cycle=self.params.referenceFiducial,
                )
            )
        results_to_save.append(NpyFile(shifted_img, "_2d_registered"))

        results_to_keep = {"shift": shift, "diffphase": diffphase, "error": error}
        return results_to_save, results_to_keep

    def merge_results(self, results: list[dict]):
        dict_shift_roi = {}
        if self.params.globalAlignment == "3D":
            alignment_results_table = Table(
                names=(
                    "aligned file",
                    "reference file",
                    "shift_z",
                    "shift_x",
                    "shift_y",
                    "error",
                    "diffphase",
                ),
                dtype=("S2", "S2", "f4", "f4", "f4", "f4", "f4"),
            )
        else:
            alignment_results_table = Table(
                names=(
                    "aligned file",
                    "reference file",
                    "shift_x",
                    "shift_y",
                    "error",
                    "diffphase",
                ),
                dtype=("S2", "S2", "f4", "f4", "f4", "f4"),
            )
        for result_dict in results:
            label_part = result_dict["cycle"]
            shift = result_dict["shift"]
            if self.params.globalAlignment == "3D" and len(shift) >= 3:
                table_entry = [
                    result_dict["tif_name"],
                    result_dict["ref_tif_name"],
                    shift[0],
                    shift[1],
                    shift[2],
                    result_dict["error"],
                    result_dict["diffphase"],
                ]
            else:
                table_entry = [
                    result_dict["tif_name"],
                    result_dict["ref_tif_name"],
                    shift[1] if len(shift) >= 3 else shift[0],
                    shift[2] if len(shift) >= 3 else shift[1],
                    result_dict["error"],
                    result_dict["diffphase"],
                ]
            dict_shift_roi[label_part] = shift.tolist()
            alignment_results_table.add_row(table_entry)

        roi = results[0]["roi"]
        dict_shifts = {f"ROI:{roi}": dict_shift_roi}

        return [JsonFile(dict_shifts), EcsvFile(alignment_results_table)]


class ApplyRegisterGlobal(Feature):
    def __init__(self, params: RegistrationParams):
        super().__init__(params)
        # self.required_data = ["barcode", "mask", "DAPI", "RNA"]
        # self.required_ref = params.referenceFiducial
        # self.required_table = ["shift"]
        self.out_folder = self.params.register_global_folder
        self.name = "ApplyRegisterGlobal"

    # def run(self, raw_2d_img, dict_shifts:dict, raw_label:str="RT42", roi_name:str = "001"):
    #      """
    #     Applies registration

    #     """
    #     if raw_label == self.params.referenceFiducial:
    #         return raw_2d_img,"_2d_registered"
    #     try:
    #         # gets shift from dictionary
    #         shift_array = dict_shifts[f"ROI:{roi_name}"][raw_label]
    #     except KeyError:
    #         shift_array = None
    #         msg = f"$ Could not find dictionary with alignment parameters for this ROI: ROI:{roi_name}, label: {raw_label}"
    #         print_log(msg)
    #         raise KeyError(msg)

    #     shift = np.asarray(shift_array)
    #     registered_2d_img = shift_image(raw_2d_img, shift)
    #     print_log(f"$ Image registered using ROI:{roi_name}, label:{raw_label}, shift={shift}")

    #     return registered_2d_img,"_2d_registered"


#      ||
#      ||
#      ||
#      ||
#      ||
#      ||
#      ||
#      ||
# No-refactored
# \            /
# \          /
#  \        /
#   \      /
#    \    /
#     \  /
#      \/

np.seterr(divide="ignore", invalid="ignore")

# =============================================================================
# FUNCTIONS
# =============================================================================


def remove_inhomogeneous_background(im, background_sigma):
    sigma_clip = SigmaClip(sigma=background_sigma)
    bkg_estimator = MedianBackground()
    bkg = Background2D(
        im,
        (64, 64),
        filter_size=(3, 3),
        sigma_clip=sigma_clip,
        bkg_estimator=bkg_estimator,
    )

    return im - bkg.background


def align_images_by_blocks(
    img_1,
    img_2,
    block_size,
    upsample_factor=100,
    min_number_pollsters=4,
    tolerance=0.1,
    shift_error_tolerance=5,
):
    block_1 = view_as_blocks(img_1, block_size)
    block_2 = view_as_blocks(img_2, block_size)
    shift_image_norm = np.zeros((block_1.shape[0], block_1.shape[1]))
    shifted_image = np.zeros((block_1.shape[0], block_1.shape[1], 2))
    rms_image = np.zeros((block_1.shape[0], block_1.shape[1]))

    for i in trange(block_1.shape[0]):
        for j in range(block_1.shape[1]):
            # using Scimage registration functions
            shift, _, _ = phase_cross_correlation(
                block_1[i, j], block_2[i, j], upsample_factor=upsample_factor
            )
            shift_image_norm[i, j] = LA.norm(shift)
            shifted_image[i, j, 0], shifted_image[i, j, 1] = shift[0], shift[1]
            img_2_aligned = shift_image(img_2, shift)

            rms_image[i, j] = np.sum(np.sum(np.abs(img_1 - img_2_aligned), axis=1))

    # [calculates optimal shifts by polling blocks showing the best RMS]

    # threshold = filters.threshold_otsu(rms_image)
    threshold = (1 + tolerance) * np.min(rms_image)
    mask = rms_image < threshold

    contours = measure.find_contours(rms_image, threshold)

    try:
        contour = sorted(contours, key=len)[-1]
    except IndexError:
        contour = np.array([0, 0])

    # [Averages shifts and errors from regions within the tolerated blocks]
    if np.any(mask):
        mean_shifts = np.mean(shifted_image[mask], axis=0)
        std_shifts = np.std(shifted_image[mask], axis=0)
        mean_shift_norm = np.mean(shift_image_norm[mask])
        mean_error = np.mean(rms_image[mask])
    else:
        # No eligible blocks: use the global fallback without empty reductions.
        mean_shifts = np.zeros(2)
        std_shifts = np.zeros(2)
        mean_shift_norm = 0.0
        mean_error = np.inf
    relative_shifts = np.abs(shift_image_norm - mean_shift_norm)

    # [calculates global shift, if it is better than the polled shift, or
    # if we do not have enough pollsters to fall back to then it does a global cross correlation!]
    mean_shifts_global, _, _ = phase_cross_correlation(
        img_1, img_2, upsample_factor=100
    )
    img_2_aligned_global = shift_image(img_2, shift)
    mean_error_global = np.sum(np.sum(np.abs(img_1 - img_2_aligned_global), axis=1))

    print_log(
        f"Block alignment error: {mean_error}, global alignment error: {mean_error_global}"
    )

    if (
        np.sum(mask) < min_number_pollsters
        or mean_error_global < mean_error
        or np.max(std_shifts) > shift_error_tolerance
    ):
        mean_shifts = mean_shifts_global
        mean_error = mean_error_global
        print_log("Falling back to global registration")

    print_log(
        f"*** Global XY shifts: {mean_shifts_global[0]:.2f} px | {mean_shifts_global[1]:.2f} px"
    )
    print_log(
        f"*** Mean polled XY shifts: {mean_shifts[0]:.2f}({std_shifts[0]:.2f}) px | {mean_shifts[1]:.2f}({std_shifts[1]:.2f}) px"
    )

    return np.array(mean_shifts), mean_error, relative_shifts, rms_image, contour


def compute_global_shift(
    image1_uncorrected, image2_uncorrected, lower_threshold, higher_threshold
):
    # [calculates unique translation for the entire image using cross-correlation]
    (
        shift,
        _,
        diffphase,
        lower_threshold,
        i_histogram,
        _,
        _,
        _,
    ) = align_2_images_cross_correlation(
        image1_uncorrected,
        image2_uncorrected,
        lower_threshold=lower_threshold,
        higher_threshold=higher_threshold,
    )

    return shift, diffphase, i_histogram, lower_threshold


def compute_shift_by_block(
    image1_uncorrected,
    image2_uncorrected,
    dict_block_size,
    tolerance,
):
    # [calculates block translations by cross-correlation and gets overall shift by polling]

    # normalizes images
    image1_uncorrected, image2_uncorrected = (
        np.float32(image1_uncorrected),
        np.float32(image2_uncorrected),
    )
    # matches histograms
    image2_uncorrected = np.float32(
        match_histograms(image2_uncorrected, image1_uncorrected)
    )
    # calculates block shifts and polls for most favourable shift
    block_size = (dict_block_size, dict_block_size)
    (
        shift,
        _,
        relative_shifts,
        rms_image,
        contour,
    ) = align_images_by_blocks(
        image1_uncorrected,
        image2_uncorrected,
        block_size,
        upsample_factor=100,
        min_number_pollsters=4,
        tolerance=tolerance,
    )
    diffphase = 0

    return (
        image1_uncorrected,
        image2_uncorrected,
        shift,
        diffphase,
        relative_shifts,
        rms_image,
        contour,
    )


def calcul_error(shifted_img, ref_img):
    shifted_img[shifted_img < 0] = 0
    error = np.sum(np.sum(np.abs(ref_img - shifted_img), axis=1))
    return error


def apply_registrations_to_filename(
    filename_to_process,
    dict_shifts,
    data_path,
    params: RegistrationParams,
    roi_name,
    projection_params: ProjectionParams,
):
    """
    Applies registration of filename_to_process

    Parameters
    ----------
    filename_to_process : str
        file to apply registration to
    dict_shifts : dict
        contains the shifts to be applied to all rois

    Returns
    -------
    None

    """
    # gets shift from dictionary

    label = os.path.basename(filename_to_process).split("_")[2]  # to FIX

    try:
        shift_array = dict_shifts[f"ROI:{roi_name}"][label]
    except KeyError:
        shift_array = None
        print_log(
            f"$ Could not find dictionary with alignment parameters for this ROI: ROI:{roi_name}, label: {label}"
        )

    if shift_array is not None:
        shift = np.asarray(shift_array)
        if shift.size > 2:
            shift = shift[1:3]
        # loads 2D image and applies registration
        im_obj = Image()
        im_obj.load_image_2d(
            filename_to_process, data_path + os.sep + projection_params.folder
        )
        im_obj.data_2d = shift_image(im_obj.data_2d, shift)
        print_log(
            f"$ Image registered using ROI:{roi_name}, label:{label}, shift={shift}"
        )

        # saves registered 2D image
        im_obj.save_image_2d(
            data_path + os.sep + params.register_global_folder,
            tag="_2d_registered",
        )

    elif label == params.referenceFiducial:
        im_obj = Image()
        im_obj.load_image_2d(
            filename_to_process, data_path + os.sep + projection_params.folder
        )
        im_obj.save_image_2d(
            data_path + os.sep + params.register_global_folder,
            tag="_2d_registered",
        )
        print_log(f"$ Saving image for referenceRT ROI:{roi_name}, label:{label}")

    else:
        print_log(
            f"# No shift found in dictionary for ROI:{roi_name}, label:{label}",
            status="WARN",
        )


def apply_registrations_to_current_folder(
    data_path,
    current_param,
    params: RegistrationParams,
    roi_name,
    projection_params: ProjectionParams,
):
    """
    This function will
    - load masks, RNA and barcode 2D projected images,
    - apply registrations
    - save registered images as npy arrays

    Parameters
    ----------
    data_path : str
        DESCRIPTION.
    current_param : core.parameters.Parameters

    Returns
    -------
    None

    """
    files_folder = glob.glob(data_path + os.sep + "*.tif")
    print_log(f"> Processing Folder: {data_path}")
    dict_filename = (
        data_path
        + os.sep
        + params.register_global_folder
        + os.sep
        + "data"
        + os.sep
        + params.outputFile
        + ".json"
    )
    dict_shifts = load_json(dict_filename)
    if len(dict_shifts) == 0:
        print_log(f"# File with dictionary not found!: {dict_filename}")
        raise ValueError(f"# File with dictionary not found!: {dict_filename}")
    else:
        print_log(f"$ Dictionary File loaded: {dict_filename}")

    # generates shifts plot
    table_plot = prepare_table_from_json(dict_shifts)
    reference_number = params.referenceFiducial
    output_path_plot = os.path.join(
        data_path, params.register_global_folder, "Shifts_barplot.png"
    )
    generate_shift_plot(table_plot, reference_number, output_path_plot)

    # generates lists of files to process
    current_param.find_files_to_process(files_folder)
    n_files = len(current_param.files_to_process)
    print_log(f"\n$ About to process {n_files} files\n")

    if len(current_param.files_to_process) > 0:
        # loops over files in file list
        for i, filename_to_process in enumerate(current_param.files_to_process):
            print_log(f"\n$ About to process file {i} \\ {n_files}")
            apply_registrations_to_filename(
                filename_to_process,
                dict_shifts,
                data_path,
                params,
                roi_name,
                projection_params,
            )


# =============================================================================
# IMAGE ALIGNMENT
# =============================================================================


def apply_xy_shift_3d_images(image, shift, parallel_execution=True, z_binning=1):
    """Apply a rigid shift to 2D or 3D images.

    For 3D images, ``shift`` can contain ``(y, x)`` for an XY-only shift or
    ``(z, y, x)`` for a full 3D shift. A nonzero Z shift is divided by
    ``z_binning`` before it is applied.

    Parameters
    ----------
    image : numpy.ndarray
        Input 2D or 3D image.
    shift
        XY shift or ZYX shift, in pixels.
    parallel_execution : bool, optional
        Apply the shift through the active Dask client when available.
    z_binning : int, optional
        Axial subsampling factor used to scale a Z shift.

    Returns
    -------
    numpy.ndarray
        Shifted image.
    """
    client = try_get_client() if parallel_execution else None
    number_planes = image.shape[0]

    if client is None:
        print_log(f"> Shifting {number_planes} planes with 1 thread...")
        if len(image.shape) == 2:
            output = shift_image(image, shift)
        elif len(image.shape) == 3:
            shift_array = np.asarray(shift)
            if shift_array.size == 2:
                shift_3d = np.array([0, shift_array[0], shift_array[1]])
            elif shift_array.size == 3:
                shift_3d = shift_array
                shift_3d[0] = shift_array[0] / z_binning
            else:
                raise ValueError(
                    f"Shift for 3D image must have 2 or 3 values, got {shift_array.size}."
                )
            print_log(f"$ shift values that will be applied = {shift_3d}")
            output = shift_image(image, shift_3d)

        else:
            raise ValueError
    else:
        shift_array = np.asarray(shift)
        if len(image.shape) == 3 and shift_array.size == 3 and shift_array[0] != 0:
            print_log(
                "! Full 3D shifts with non-zero Z are applied in single-thread mode.",
                status="WARN",
            )
            output = shift_image(image, shift_array)
        else:
            if len(image.shape) == 3 and shift_array.size == 3:
                shift = shift_array[1:3]
            print_log(
                f"> Shifting {number_planes} planes using {len(client.scheduler_info()['workers'])} workers..."
            )

            image_list_scattered = scatter_3d_image(image)

            futures = [
                client.submit(shift_image, img, shift) for img in image_list_scattered
            ]

            output = reassemble_3d_image(client, futures, image.shape)

            del futures
            del image_list_scattered

    print_log("$ Done shifting 3D image.")

    return output


def apply_shift_3d_images(image, shift):
    """Applies a rigid shift to a 3D image in one interpolation call.

    Parameters
    ----------
    image : numpy.ndarray
        Input 3D image in (z, x, y) axis order.
    shift : array-like
        Shift values as either (x, y) or (z, x, y).
        If only 2 values are provided, z-shift defaults to 0.

    Returns
    -------
    numpy.ndarray
        Shifted 3D image.
    """
    if image.ndim != 3:
        raise ValueError(f"Expected a 3D image, got ndim={image.ndim}.")

    shift_array = np.asarray(shift, dtype=float).flatten()
    if shift_array.size == 2:
        shift_3d = np.array([0.0, shift_array[0], shift_array[1]])
    elif shift_array.size == 3:
        shift_3d = shift_array
    else:
        raise ValueError(
            f"Shift for 3D image must have 2 or 3 values, got {shift_array.size}."
        )

    print_log(
        f"> Applying direct 3D shift with scipy.ndimage.shift: [{shift_3d[0]:.2f}, {shift_3d[1]:.2f}, {shift_3d[2]:.2f}]"
    )
    output = shift_image(image, shift_3d)
    print_log("$ Done shifting 3D image.")
    return output


def _register_3d_block(args):
    i, j, ref_block, target_block, upsample_factor = args

    shift_xyz, _, _ = phase_cross_correlation(
        ref_block,
        target_block,
        upsample_factor=upsample_factor,
    )

    return i, j, shift_xyz


def image_block_alignment_3d_fast(
    images,
    block_size_xy=256,
    upsample_factor=100,
    n_workers=None,
    dtype=np.float32,
):
    """
    Estimate local XYZ shifts between two 3D images using block-wise 3D phase correlation.
    """

    if len(images) != 2:
        raise ValueError(f"Number of images must be 2, not {len(images)}")

    ref_img = np.asarray(images[0], dtype=dtype)
    target_img = np.asarray(images[1], dtype=dtype)

    if ref_img.shape != target_img.shape:
        raise ValueError(f"Image shapes differ: {ref_img.shape} vs {target_img.shape}")

    num_planes, ny, nx = ref_img.shape

    if ny % block_size_xy != 0 or nx % block_size_xy != 0:
        raise ValueError(
            f">>> Image XY dimensions {(ny, nx)} must be divisible by "
            f"block_size_xy={block_size_xy}"
        )

    block_size = (num_planes, block_size_xy, block_size_xy)

    print_log("$ Breaking images into 3D blocks")

    block_ref = view_as_blocks(ref_img, block_shape=block_size)[0]
    block_target = view_as_blocks(target_img, block_shape=block_size)[0]

    nby, nbx = block_ref.shape[:2]

    shift_z = np.empty((nby, nbx), dtype=dtype)
    shift_y = np.empty((nby, nbx), dtype=dtype)
    shift_x = np.empty((nby, nbx), dtype=dtype)

    tasks = (
        (i, j, block_ref[i, j], block_target[i, j], upsample_factor)
        for i in range(nby)
        for j in range(nbx)
    )

    print_log(f"$ Estimating XYZ shifts for {nby * nbx} blocks")

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        for i, j, shift_xyz in tqdm(
            executor.map(_register_3d_block, tasks),
            total=nby * nbx,
        ):
            shift_z[i, j] = shift_xyz[0]
            shift_y[i, j] = shift_xyz[1]
            shift_x[i, j] = shift_xyz[2]

    return [shift_z, shift_y, shift_x], block_ref, block_target


def image_block_alignment_3d(
    images, block_size_xy=256, upsample_factor=100, n_workers=None
):
    # sanity checks
    if len(images) < 2:
        sys.exit(f"# Error, number of images must be 2, not {len(images)}")

    if images[0].shape != images[1].shape:
        raise ValueError(f"Image shapes differ: {images[0].shape} vs {images[1].shape}")

    # - break in blocks
    num_planes = images[0].shape[0]
    block_size = (num_planes, block_size_xy, block_size_xy)

    print_log("$ Breaking images into blocks")
    blocks = [view_as_blocks(x, block_shape=block_size)[0] for x in images[:2]]

    block_ref = blocks[0]
    block_target = blocks[1]

    # - loop thru blocks and calculates block shift in xyz:
    shift_matrices = [np.zeros(block_ref.shape[:2]) for _ in range(3)]
    number_blocks = block_ref.shape[0] * block_ref.shape[1]
    tasks = (
        (i, j, block_ref[i, j], block_target[i, j], upsample_factor)
        for i in range(block_ref.shape[0])
        for j in range(block_ref.shape[1])
    )

    print_log(f"$ Estimating XYZ shifts for {number_blocks} blocks")

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        for i, j, shifts_xyz in tqdm(
            executor.map(_register_3d_block, tasks),
            total=number_blocks,
        ):
            for matrix, _shift in zip(shift_matrices, shifts_xyz):
                matrix[i, j] = _shift

    return shift_matrices, block_ref, block_target


def _normalize_image_for_overlay(image):
    max_value = np.max(image)
    return image / max_value if max_value > 0 else image


def _overlay_ref_target_slice(ref_slice, target_slice):
    ref_slice, _, _, _, _ = image_adjust(
        ref_slice, lower_threshold=0.5, higher_threshold=0.9999
    )
    target_slice, _, _, _, _ = image_adjust(
        target_slice, lower_threshold=0.5, higher_threshold=0.9999
    )
    return np.dstack([ref_slice, target_slice, np.zeros_like(ref_slice)])


def _reassemble_shifted_block_volumes(block_ref, block_target, shift_matrices=None):
    number_blocks_y, number_blocks_x = block_ref.shape[:2]
    number_planes, block_size_y, block_size_x = block_ref.shape[2:]

    image_shape = (
        number_planes,
        number_blocks_y * block_size_y,
        number_blocks_x * block_size_x,
    )
    ref_volume = np.zeros(image_shape)
    target_volume = np.zeros(image_shape)

    for i in range(number_blocks_y):
        y_slice = slice(i * block_size_y, (i + 1) * block_size_y)
        for j in range(number_blocks_x):
            x_slice = slice(j * block_size_x, (j + 1) * block_size_x)
            ref_volume[:, y_slice, x_slice] = block_ref[i, j]

            target_block = block_target[i, j]
            if shift_matrices is not None:
                shift_3d = np.array([matrix[i, j] for matrix in shift_matrices])
                target_block = shift_image(target_block, shift_3d)
            target_volume[:, y_slice, x_slice] = target_block

    return ref_volume, target_volume


def _slice_positions(length, number_slices):
    return np.linspace(0, length - 1, num=number_slices + 2, dtype=int)[1:-1]


def _combine_blocks_image_by_slices(
    block_ref,
    block_target,
    shift_matrices=None,
    axis1=1,
    number_slices=5,
    return_slice_positions=False,
):
    ref_volume, target_volume = _reassemble_shifted_block_volumes(
        block_ref, block_target, shift_matrices=shift_matrices
    )

    ref_volume = _normalize_image_for_overlay(ref_volume.astype(float))
    target_volume = _normalize_image_for_overlay(target_volume.astype(float))

    if axis1 == 1:
        positions = _slice_positions(ref_volume.shape[1], number_slices)
        overlays = [
            _overlay_ref_target_slice(ref_volume[:, y, :], target_volume[:, y, :])
            for y in positions
        ]
    elif axis1 == 2:
        positions = _slice_positions(ref_volume.shape[2], number_slices)
        overlays = [
            _overlay_ref_target_slice(ref_volume[:, :, x], target_volume[:, :, x])
            for x in positions
        ]
    else:
        raise ValueError(
            f"Slice rendering is only available for axis1=1 or 2, not {axis1}"
        )

    separator = np.zeros((1, overlays[0].shape[1], 3))
    separator[:, :, 2] = 0.5

    output_rows = []
    for overlay in overlays:
        output_rows.extend([overlay, separator])

    output = np.vstack(output_rows[:-1])
    if return_slice_positions:
        return output, positions

    return output


def _calculate_block_similarity_matrices(
    block_ref, block_target, shift_matrices=None, axis1=0
):
    number_blocks_y, number_blocks_x = block_ref.shape[:2]
    ssim_as_blocks = np.zeros((number_blocks_y, number_blocks_x))
    mse_as_blocks = np.zeros((number_blocks_y, number_blocks_x))
    nrmse_as_blocks = np.zeros((number_blocks_y, number_blocks_x))

    for i in range(number_blocks_y):
        for j in range(number_blocks_x):
            imgs = [block_ref[i, j]]
            if shift_matrices is not None:
                shift_3d = np.array([matrix[i, j] for matrix in shift_matrices])
                imgs.append(shift_image(block_target[i, j], shift_3d))
            else:
                imgs.append(block_target[i, j])

            imgs = [np.sum(x, axis=axis1) for x in imgs]
            imgs = [exposure.rescale_intensity(x, out_range=(0, 1)) for x in imgs]
            imgs = [
                image_adjust(x, lower_threshold=0.5, higher_threshold=0.9999)[0]
                for x in imgs
            ]

            nrmse_as_blocks[i, j] = normalized_root_mse(
                imgs[0], imgs[1], normalization="euclidean"
            )
            mse_as_blocks[i, j] = mean_squared_error(imgs[0], imgs[1])
            ssim_as_blocks[i, j] = ssim(
                imgs[0], imgs[1], data_range=imgs[1].max() - imgs[1].min()
            )

    return ssim_as_blocks, mse_as_blocks, nrmse_as_blocks


def combine_blocks_image_by_reprojection(
    block_ref,
    block_target,
    shift_matrices=None,
    axis1=0,
    number_slices=5,
    return_slice_positions=False,
):
    """
    This routine will overlap block_ref and block_target images block by block.
    block_ref will be used as a template.
    - block_target will be first translated in ZXY using the corresponding values in shift_matrices
    to realign each block
    - then an rgb image will be created with block_ref in the red channel, and the reinterpolated
    block_target block in the green channel.
    - for XY projections, the Blue channel is used for the grid to improve visualization of blocks.
    - for XZ and YZ views, evenly-spaced slices are displayed as a montage, following the
    reference/target overlay style used by RefDiff3DSlicesFile.


    Parameters
    ----------
    block_ref : numpy.ndarray
        return of view_as_blocks()
    block_target : numpy.ndarray
        return of view_as_blocks()
    shift_matrices : list[numpy.ndarray]
        index 0 contains Z, index 1 X and index 2 Y
    axis1 : int
        axis used for the reprojection: The default is 0.
        - 0 means an XY projection
        - 1 a montage of XZ slices sampled across Y
        - 2 a montage of YZ slices sampled across X
    number_slices : int
        number of XZ/YZ slices to sample for the montage when axis1 is 1 or 2.
    return_slice_positions : bool
        when True for XZ/YZ montages, append the sampled Y/X pixel positions
        to the returned tuple.

    Returns
    -------
    output : NPY array of size im_size x im_size x 3
        rgb image.
    ssim_as_blocks = NPY array of size number_blocks x number_blocks
        Structural similarity index between ref and target blocks
    """
    if axis1 in (1, 2):
        slice_output = _combine_blocks_image_by_slices(
            block_ref,
            block_target,
            shift_matrices=shift_matrices,
            axis1=axis1,
            number_slices=number_slices,
            return_slice_positions=return_slice_positions,
        )
        if return_slice_positions:
            output, slice_positions = slice_output
        else:
            output = slice_output
        ssim_as_blocks, mse_as_blocks, nrmse_as_blocks = (
            _calculate_block_similarity_matrices(
                block_ref,
                block_target,
                shift_matrices=shift_matrices,
                axis1=axis1,
            )
        )
        if return_slice_positions:
            return (
                output,
                ssim_as_blocks,
                mse_as_blocks,
                nrmse_as_blocks,
                slice_positions,
            )

        return output, ssim_as_blocks, mse_as_blocks, nrmse_as_blocks

    number_blocks_y, number_blocks_x = block_ref.shape[:2]
    block_sizes = list(block_ref.shape[2:])
    block_sizes.pop(axis1)
    block_counts = [number_blocks_y, number_blocks_x]
    img_sizes = [
        block_size * block_count
        for block_size, block_count in zip(block_sizes, block_counts)
    ]

    # gets ranges for slicing
    slice_coordinates = [
        [range(x * block_size, (x + 1) * block_size) for x in range(block_count)]
        for block_size, block_count in zip(block_sizes, block_counts)
    ]

    # creates output images
    output = np.zeros((img_sizes[0], img_sizes[1], 3))
    ssim_as_blocks = np.zeros((number_blocks_y, number_blocks_x))
    mse_as_blocks = np.zeros((number_blocks_y, number_blocks_x))
    nrmse_as_blocks = np.zeros((number_blocks_y, number_blocks_x))

    # blank image for blue channel to show borders between blocks
    blue = np.zeros(block_sizes)
    blue[0, :], blue[:, 0], blue[:, -1], blue[-1, :] = [0.5] * 4

    # reassembles image
    # takes one plane block
    for i, i_slice in enumerate(tqdm(slice_coordinates[0])):
        for j, j_slice in enumerate(slice_coordinates[1]):
            imgs = [block_ref[i, j]]
            if shift_matrices is not None:
                shift_3d = np.array(
                    [x[i, j] for x in shift_matrices]
                )  # gets 3D shift from block decomposition
                imgs.append(
                    shift_image(block_target[i, j], shift_3d)
                )  # realigns and appends to image list
            else:
                imgs.append(
                    block_target[i, j]
                )  # appends original target with no re-alignment

            imgs = [np.sum(x, axis=axis1) for x in imgs]  # projects along axis1
            imgs = [
                exposure.rescale_intensity(x, out_range=(0, 1)) for x in imgs
            ]  # rescales intensity values
            imgs = [
                image_adjust(x, lower_threshold=0.5, higher_threshold=0.9999)[0]
                for x in imgs
            ]  # adjusts pixel intensities

            nrmse_as_blocks[i, j] = normalized_root_mse(
                imgs[0], imgs[1], normalization="euclidean"
            )
            mse_as_blocks[i, j] = mean_squared_error(imgs[0], imgs[1])
            ssim_as_blocks[i, j] = ssim(
                imgs[0], imgs[1], data_range=imgs[1].max() - imgs[1].min()
            )

            imgs.append(blue)  # appends last channel with grid

            rgb = np.dstack(imgs)  # makes block rgb image

            output[i_slice[0] : i_slice[-1] + 1, j_slice[0] : j_slice[-1] + 1, :] = (
                rgb  # inserts block into final rgb stack
            )

    return output, ssim_as_blocks, mse_as_blocks, nrmse_as_blocks


def align_2_images_cross_correlation(
    image1_uncorrected,
    image2_uncorrected,
    lower_threshold=0.999,
    higher_threshold=0.9999999,
    upsample_factor=100,
):
    """
    Aligns 2 images by contrast adjust and cross correlation
    Parameters
    ----------
    img_reference : TYPE
        DESCRIPTION.
    img_2 : TYPE
        DESCRIPTION.

    Returns
    -------
    shift : TYPE
        DESCRIPTION.
    error : TYPE
        DESCRIPTION.
    diffphase : TYPE
        DESCRIPTION.
    lower_threshold : TYPE
        DESCRIPTION.
    i_histogram : TYPE
        DESCRIPTION.
    image2_corrected : TYPE
        DESCRIPTION.
    image1_adjusted : TYPE
        DESCRIPTION.
    image2_adjusted : TYPE
        DESCRIPTION.
    image2_corrected_raw : TYPE
        DESCRIPTION.

    """

    (
        image1_adjusted,
        hist1_before,
        hist1_after,
        lower_cutoff1,
        _,
    ) = image_adjust(
        image1_uncorrected,
        lower_threshold=lower_threshold,
        higher_threshold=higher_threshold,
    )
    (
        image2_adjusted,
        hist2_before,
        hist2_after,
        lower_cutoff2,
        _,
    ) = image_adjust(
        image2_uncorrected,
        lower_threshold=lower_threshold,
        higher_threshold=higher_threshold,
    )

    # zips histograms
    lower_threshold = {"Im1": lower_cutoff1, "Im2": lower_cutoff2}
    i_histogram = {
        "Im1": (hist1_before, hist1_after),
        "Im2": (hist2_before, hist2_after),
    }

    # calculates shift
    shift, error, diffphase = phase_cross_correlation(
        image1_adjusted, image2_adjusted, upsample_factor=upsample_factor
    )

    # corrects image
    # The shift corresponds to the pixel offset relative to the reference image
    image2_corrected = shift_image(image2_adjusted, shift)
    image2_corrected = exposure.rescale_intensity(image2_corrected, out_range=(0, 1))

    return (
        shift,
        error,
        diffphase,
        lower_threshold,
        i_histogram,
        image2_corrected,
        image1_adjusted,
        image2_adjusted,
    )


# Functions for global_register shifts plot
def prepare_table_from_json(json_data):
    # Reads shifts JSON dictionary of format: {"ROI:001": { "RT10": [z,x,y] or "RT10": [x,y] }
    roi_dict = next(iter(json_data.values()), {})
    rows = []
    z_axis = True
    for name, shifts in roi_dict.items():
        match = re.search(r"\d+", name)
        index_nb = int(match.group()) if match else None

        # Handles 2D or 3D shifts
        if len(shifts) == 2:
            x, y = shifts
            z = None
            z_axis = False
        elif len(shifts) == 3:
            z, x, y = shifts
        else:
            raise ValueError("Bad shift length")

        rows.append(
            {
                "label": name,
                "sort_num": index_nb,
                "shift_x": x,
                "shift_y": y,
                "shift_z": z,
            }
        )

    table = pd.DataFrame(rows)
    table = table.sort_values(by="sort_num")
    table = table.set_index("label").drop(columns="sort_num")

    if not z_axis:
        table = table.drop(columns=["shift_z"])
    if z_axis:
        if table["shift_z"].isna().all() or (table["shift_z"].fillna(0) == 0).all():
            table = table.drop(columns=["shift_z"])
    return table


def extract_reference_cycle(ref):
    ref = str(ref)
    if not ref:
        return None
    match = re.search(r"\d+", ref)
    return int(match.group()) if match else None


def generate_shift_plot(table, ref, output_path):
    table.index = table.index.astype(str)
    cols = [c for c in table.columns if table[c].notna().any()]
    n_bars = len(table.index)
    ref = str(extract_reference_cycle(ref))
    # max 50 rows
    subplot_size = 50
    n_subplot = math.ceil(n_bars / subplot_size)
    # comparable axes
    y_min = table[cols].min().min()
    y_max = table[cols].max().max()
    for i in range(n_subplot):
        subplot = table.iloc[i * subplot_size : (i + 1) * subplot_size]
        n_subplot_bars = len(subplot.index)

        # figure size per subplot
        fig_dx = max(10, n_subplot_bars * 0.6)
        fig_dy = 5 * len(cols)
        fig, axes = plt.subplots(len(cols), 1, figsize=(fig_dx, fig_dy))

        if len(cols) == 1:
            axes = [axes]
        colors = dict(zip(cols, ["darkblue", "cornflowerblue", "mediumslateblue"]))

        # label rotation and size
        if n_subplot_bars > 15:
            rotation = 45
            fontsize = 7
        elif n_subplot_bars > 8:
            rotation = 30
            fontsize = 9
        else:
            rotation = 0
            fontsize = 10

        for ax, col in zip(axes, cols):
            subplot[col].plot.bar(ax=ax, color=colors[col])
            pad = 0.05 * (y_max - y_min)
            ax.set_ylim(y_min - pad, y_max + pad)
            ax.set_title(col)
            ax.set_xticklabels(subplot.index, rotation=rotation, fontsize=fontsize)
            if ref in subplot.index:
                idx = subplot.index.get_loc(ref)
                ax.get_xticklabels()[idx].set_color("red")

            ax.grid(axis="y", linestyle="--", alpha=0.7)

        axes[-1].set_xlabel("Cycle Name")
        plt.tight_layout()
        if n_subplot == 1:
            save_path = output_path
        else:
            base, ext = output_path.rsplit(".", 1)
            save_path = f"{base}_part{i+1}.{ext}"

        plt.savefig(save_path, dpi=300)
        plt.close()
