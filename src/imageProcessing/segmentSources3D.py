#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Mar 15 15:41:58 2021

@author: marcnol

Purpose: Localizes spots in 3D

steps:
    - load 3D file for cycle <i>
    - subtract background
    - load global alignment for this cycle
    - re-align 3D image using XY alignment
    - segment objects to get labeled masks
    - Get weighted moments and gaussian fits

    - display results:
        - overlap XY, XZ, YZ image projections with moment and gaussian fits
    - output results in a Table() using same formatting as that used in segmentMasks.py

"""

# =============================================================================
# IMPORTS
# =============================================================================

import glob
import os
import uuid
from datetime import datetime
from time import perf_counter
from typing import Optional

import numpy as np
from apifish.identification.spot_modeling import fit_subpixel
from apifish.image import projection
from astropy.table import Table, vstack
from scipy.stats import skew
from skimage import exposure, io
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops
from traceratops.core.localization_table import create_output_table

from core.dask_cluster import try_get_client
from core.parameters import (
    AcquisitionParams,
    ProjectionParams,
    RegistrationParams,
    SegmentationParams,
    load_alignment_dict,
    print_dict,
)
from core.pyhim_logging import print_log, print_session_name, write_string_to_file
from core.saving import _plot_image_3d
from imageProcessing.alignImages import apply_xy_shift_3d_images
from imageProcessing.imageProcessing import image_adjust, preprocess_3d_image
from imageProcessing.makeProjections import reinterpolate_z
from imageProcessing.segmentation3D import (
    PointDetections3D,
    Segmentation3D,
    spotiflow_coordinate_mode,
)
from imageProcessing.segmentMasks import (
    _deblend_3d_segmentation_advanced,
)

# =============================================================================
# CLASSES
# =============================================================================


class Localize3D:
    def __init__(
        self,
        param,
        roi_name: str,
        acq_params: AcquisitionParams,
        proj_params: ProjectionParams,
        reg_params: RegistrationParams,
        seg_params: SegmentationParams,
        parallel=False,
    ):
        self.current_param = param
        self.parallel = parallel

        self.p = {}
        self.number_rois = None
        self.dict_shifts = None
        self.dict_shifts_available = None
        self.roi = roi_name
        self.filenames_to_process_list = []
        self.inner_parallel_loop = None
        self.output_filename = None
        self.single_file_to_process = None

        # parameters from parameters.json
        self.p["referenceBarcode"] = reg_params.referenceFiducial
        self.p["brightest"] = seg_params.brightest
        self.p["blockSizeXY"] = proj_params.block_size
        self.p["regExp"] = acq_params.fileNameRegExp
        self.p["zBinning"] = acq_params.zBinning

        self.p["zWindow"] = int(proj_params.zwindows / self.p["zBinning"])
        self.p["pixelSizeXY"] = acq_params.pixelSizeXY
        self.p["pixelSizeZ"] = acq_params.pixelSizeZ

        # decides what segmentation method to use
        self.p["3Dmethod"] = seg_params._3Dmethod
        self.p["spotiflow"] = seg_params.spotiflow
        self.segmenter = Segmentation3D()
        self.p["reducePlanes"] = seg_params.reducePlanes

        # parameters used for 3D segmentation and deblending
        self.p["threshold_over_std"] = seg_params._3D_threshold_over_std
        self.p["sigma"] = seg_params._3D_sigma
        box_size = seg_params._3D_boxSize
        self.p["boxSize"] = (box_size, box_size)
        self.p["area_min"] = seg_params._3D_area_min
        self.p["area_max"] = seg_params._3D_area_max
        self.p["nlevels"] = seg_params._3D_nlevels
        self.p["contrast"] = seg_params._3D_contrast

        # parameters for stardist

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

        model_name = self._select_stardist_model(None, seg_params, base_dir)
        self.p["stardist_basename"] = base_dir
        self.p["stardist_network"] = model_name
        # parameters used for 3D gaussian fitting
        self.p["voxel_size_z"] = float(1000 * self.p["pixelSizeZ"] * self.p["zBinning"])
        self.p["voxel_size_yx"] = float(1000 * self.p["pixelSizeXY"])
        self.p["psf_z"] = seg_params._3D_psf_z
        self.p["psf_yx"] = seg_params._3D_psf_yx

        # range used for adjusting image levels during pre-precessing
        self.p["lower_threshold"] = seg_params._3D_lower_threshold
        self.p["higher_threshold"] = seg_params._3D_higher_threshold

        # parameters used for plotting 3D image
        # sets the number of planes around the center of the image used to represent localizations in XZ and ZY
        self.p["windowDisplay"] = 10

    def _select_stardist_model(
        self, label: Optional[str], seg_params: SegmentationParams, base_dir: str
    ) -> str:
        """Return the appropriate Stardist model name based on the label.

        If a custom network is configured and present on disk it is used.
        Otherwise, fall back to label-specific defaults.
        """

        if seg_params.stardist_network3D is not None:
            candidate_path = os.path.join(base_dir, seg_params.stardist_network3D)
            if os.path.exists(candidate_path):
                return seg_params.stardist_network3D

        if label == "DAPI":
            return "DAPI_3D_stardist_17032021_deconvolved"
        if label == "mask":
            return "PSF_3D_stardist_20210618_simu_deconvolved_thresh_0_01"

        return "PSF_3D_stardist_20210618_simu_deconvolved_thresh_0_01"

    def plot_image_3d(self, image_3d, localizations=None, masks=None, normalize_b=None):
        """
        makes list with XY, XZ and ZY projections and sends for plotting

        Parameters
        ----------
        image_3d : numpy.ndarray
            image in 3D.
        localizations : list
            list of localizations to overlay onto 3D image. The default is None.

        Returns
        -------
        matplotlib.figure.Figure

        """
        window = self.p["windowDisplay"]
        return _plot_image_3d(
            image_3d,
            localizations=localizations,
            masks=masks,
            normalize_b=normalize_b,
            window=window,
        )

    def _segment_3d_volumes(self, image_3d_aligned):
        return self.segmenter.segment_sources(
            image_3d_aligned, self.p, self.inner_parallel_loop
        )

    def segment_sources_3d_file(self, filename_to_process, data_path, seg_params):
        cycle_started = perf_counter()
        timings = {}
        p = self.p
        coordinate_mode = (
            spotiflow_coordinate_mode(p.get("spotiflow", {}))
            if p["3Dmethod"] == "spotiflow"
            else "gaussian"
        )
        # excludes the reference fiducial and processes files in the same ROI
        roi = self.current_param.decode_file_parts(
            os.path.basename(filename_to_process)
        )["roi"]
        label = str(
            self.current_param.decode_file_parts(os.path.basename(filename_to_process))[
                "cycle"
            ]
        )

        self.p["stardist_network"] = self._select_stardist_model(
            label, seg_params, self.p["stardist_basename"]
        )

        # creates Table that will hold results
        output_table = new_localization_table()
        output_table.meta["coordinate_mode"] = coordinate_mode

        # - load  and preprocesses 3D fiducial file
        print_log(f"\n\n>>>Processing roi:[{roi}] cycle:[{label}]<<<")
        print_log(f"$ File:{os.path.basename(filename_to_process)}")
        stage_started = perf_counter()
        image_3d_0 = io.imread(filename_to_process).squeeze()
        timings["image_loading"] = perf_counter() - stage_started
        stage_started = perf_counter()

        # reinterpolates image in z if necessary
        image_3d_0 = reinterpolate_z(
            image_3d_0, range(0, image_3d_0.shape[0], p["zBinning"]), mode="remove"
        )

        timings["z_resampling"] = perf_counter() - stage_started
        stage_started = perf_counter()

        # restricts analysis to a sub volume containing sources
        if p["reducePlanes"]:
            _, z_range, _ = projection.reinterpolate_focal_plane(
                image_3d_0, block_size_xy=p["blockSizeXY"], window=p["zWindow"]
            )
            z_correction = z_range[1][0]
            image_3d = image_3d_0[z_range[1], :, :].copy()
            print_log(
                f"$ Focal plane found: {z_range[0]}, z_range = {z_range[1]}, image_size = {image_3d.shape}"
            )
        else:
            image_3d = image_3d_0.copy()
            z_correction = 0
            print_log(f"$ z_range used = 0-{image_3d.shape[0]}")

        # preprocesses image by background subtraction and level normalization
        if p["3Dmethod"] == "thresholding":
            image_3d = preprocess_3d_image(
                image_3d,
                p["lower_threshold"],
                p["higher_threshold"],
                parallel_execution=self.inner_parallel_loop,
            )

        timings["plane_selection_and_background"] = perf_counter() - stage_started
        stage_started = perf_counter()

        # drifts 3D stack in XY or XYZ
        shift = None
        if self.dict_shifts_available and label != p["referenceBarcode"]:
            # uses existing shift calculated by align_images
            try:
                shift = self.dict_shifts[f"ROI:{roi}"][label]
                print_log("> Applying existing shift...")
            except KeyError:
                shift = None

        if shift is None and label != p["referenceBarcode"]:
            raise SystemExit(
                f"> Existing with ERROR: Could not find dictionary with alignment \
                    parameters for this ROI: ROI:{self.roi}, label: {label}"
            )

        # applies XY or XYZ shift to 3D stack
        if label != p["referenceBarcode"]:

            shift_arr = np.asarray(shift)
            if shift_arr.size >= 3:
                shift_arr[0] = shift_arr[0] / p["zBinning"]
                print_log(
                    f"$ Applies shift (z,x,y) = [{shift_arr[0]:.2f}, {shift_arr[1]:.2f}, {shift_arr[2]:.2f}]"
                )
            else:
                print_log(
                    f"$ Applies shift (x,y) = [{shift_arr[0]:.2f}, {shift_arr[1]:.2f}]"
                )

            # Convert back to original format after modification
            shift = shift_arr.tolist()  # or tuple(shift_arr)

            image_3d_aligned = apply_xy_shift_3d_images(
                image_3d, shift, parallel_execution=self.inner_parallel_loop
            )
        else:
            print_log("$ Running reference fiducial cycle: no shift applied!")
            shift = np.array([0.0, 0.0])
            image_3d_aligned = image_3d

        timings["registration"] = perf_counter() - stage_started
        context = f"[localize_3d] ROI={roi} cycle={label} backend={p['3Dmethod']}"
        preprocessing_finished = perf_counter()
        timings["preprocessing"] = preprocessing_finished - cycle_started
        print_log(
            f"{context}: preprocessing completed in {timings['preprocessing']:.3f} s"
        )
        print_log(f"{context}: segmentation started")
        segmentation_started = perf_counter()
        try:
            detection = self._segment_3d_volumes(image_3d_aligned)
        except Exception:
            print_log(
                f"{context}: segmentation FAILED after {perf_counter() - segmentation_started:.2f} s",
                status="WARN",
            )
            raise
        segmentation_finished = perf_counter()
        timings["segmentation"] = segmentation_finished - segmentation_started
        print_log(
            f"{context}: segmentation completed in {timings['segmentation']:.3f} s"
        )
        stage_started = perf_counter()
        native = detection if isinstance(detection, PointDetections3D) else None
        if native is None:
            _, segmented_image_3d = detection
            segmented_image_3d = _deblend_3d_segmentation_advanced(segmented_image_3d)
            metrics = get_mask_properties_advanced(segmented_image_3d, image_3d_aligned)
            kept = None
        else:
            metrics, kept = measure_point_detections(native.points, image_3d_aligned, p)
            segmented_image_3d = np.zeros(image_3d_aligned.shape, dtype=np.uint8)
        (
            spots,
            snr_list,
            spot_pixel_percentage,
            mean_intensity_list,
            skew_list,
            patch_size,
            object_class,
            flux_list,
            roundness_list,
        ) = metrics
        probabilities = (
            np.full(len(spots), np.nan)
            if native is None
            else native.probabilities[kept]
        )
        native_buids = {}  # detection index -> final main-table UUID

        timings["quality_measurements"] = perf_counter() - stage_started
        print_log(
            f"{context}: quality measurements completed in {timings['quality_measurements']:.3f} s"
        )
        timings.update(
            gaussian_fitting=0.0,
            table_construction=0.0,
            plotting_and_image_output=0.0,
            native_audit_output=0.0,
        )
        number_sources = len(mean_intensity_list)
        print_log(
            f"$ Number of sources detected by image segmentation: {number_sources}"
        )

        if number_sources > 0:
            if native is not None and coordinate_mode == "native":
                spots_subpixel = spots.copy()
                print_log(
                    f"{context}: using native Spotiflow subpixel coordinates; Gaussian fitting skipped"
                )
            else:
                print_log("> Refits spots using gaussian 3D fittings...")

                stage_started = perf_counter()
                print_log(" > Rescales image values after reinterpolation")
                image_3d_aligned = exposure.rescale_intensity(
                    image_3d_aligned, out_range=(0, 1)
                )  # removes negative intensity levels

                # calls bigfish to get 3D sub-pixel coordinates based on 3D gaussian fitting
                try:
                    # version 0.4
                    spots_subpixel = fit_subpixel(
                        image_3d_aligned,
                        spots,
                        voxel_size_z=p["voxel_size_z"],
                        voxel_size_yx=p["voxel_size_yx"],
                        psf_z=p["psf_z"],
                        psf_yx=p["psf_yx"],
                    )
                except TypeError:
                    # version > 0.5
                    spots_subpixel = fit_subpixel(
                        image_3d_aligned,
                        spots,
                        (
                            p["voxel_size_z"],
                            p["voxel_size_yx"],
                            p["voxel_size_yx"],
                        ),  # voxel size
                        (p["psf_z"], p["psf_yx"], p["psf_yx"]),
                    )  # spot radius

                if native is not None:
                    if spots_subpixel.shape != spots.shape:
                        raise RuntimeError(
                            "Gaussian refinement changed the number of Spotiflow detections"
                        )
                    invalid = (
                        ~np.isfinite(spots_subpixel).all(axis=1)
                        | (spots_subpixel < 0).any(axis=1)
                        | (spots_subpixel >= np.asarray(image_3d_aligned.shape)).any(
                            axis=1
                        )
                    )
                    if invalid.any():
                        print_log(
                            "Retaining Spotiflow seeds for invalid Gaussian coordinates",
                            status="WARN",
                        )
                        spots_subpixel[invalid] = spots[invalid]

                timings["gaussian_fitting"] = perf_counter() - stage_started
                print_log(
                    f"{context}: Gaussian fitting completed in {timings['gaussian_fitting']:.3f} s"
                )
            stage_started = perf_counter()
            print_log(" > Updating table and saving results")

            # updates table
            for i in range(spots_subpixel.shape[0]):
                z, x, y = spots_subpixel[i, :]
                buid = str(uuid.uuid4())
                if native is not None:
                    native_buids[int(kept[i])] = buid
                table_entry = [
                    buid,
                    roi,
                    0,
                    int(label.split("RT")[1]),
                    i,
                    z + z_correction,
                    y,
                    x,
                    snr_list[i],
                    spot_pixel_percentage[i],
                    skew_list[i],
                    patch_size[i],
                    object_class[i],
                    mean_intensity_list[i],
                    flux_list[i],
                    roundness_list[i],
                    probabilities[i],
                ]
                output_table.add_row(table_entry)

            timings["table_construction"] = perf_counter() - stage_started
            stage_started = perf_counter()
            # represents image in 3D with localizations
            figures = []
            if p["3Dmethod"] in ("stardist", "spotiflow"):
                image_3d_aligned = image_adjust(
                    image_3d_aligned,
                    lower_threshold=p["lower_threshold"],
                    higher_threshold=p["higher_threshold"],
                )[0]

            figures.append(
                [
                    self.plot_image_3d(
                        image_3d_aligned,
                        masks=segmented_image_3d,
                        localizations=[spots_subpixel, spots],
                    ),
                    "_3DimageNlocalizations.png",
                ]
            )

            # saves figures
            output_filenames = [
                data_path
                + os.sep
                + seg_params.localize_3d_folder
                + os.sep
                + os.path.basename(filename_to_process)
                + x[1]
                for x in figures
            ]

            for fig, file in zip(figures, output_filenames):
                fig[0].savefig(file)

            timings["plotting_and_image_output"] = perf_counter() - stage_started

        stage_started = perf_counter()
        if native is not None:
            audit = Table(
                names=(
                    "detection_id",
                    "Buid",
                    "ROI #",
                    "Barcode #",
                    "zcentroid",
                    "xcentroid",
                    "ycentroid",
                    "spotiflow_probability",
                    "status",
                ),
                dtype=(int, "U36", int, int, float, float, float, float, "U32"),
            )
            for index, (point, probability) in enumerate(
                zip(native.points, native.probabilities)
            ):
                z, y, x = point
                audit.add_row(
                    (
                        index,
                        native_buids.get(index, ""),
                        int(roi),
                        int(label.split("RT")[1]),
                        z + z_correction,
                        x,
                        y,
                        probability,
                        "exported" if index in native_buids else "measurement_rejected",
                    )
                )
            audit.meta["coordinates"] = (
                f"Spotiflow native subpixel points, aligned/subsampled pixels, crop offset restored; main coordinate_mode={coordinate_mode}"
            )
            audit.meta["coordinate_mode"] = coordinate_mode
            audit.meta["source_image"] = os.path.basename(filename_to_process)
            audit_path = os.path.join(
                data_path,
                seg_params.localize_3d_folder,
                "data",
                os.path.basename(filename_to_process) + "_spotiflow_native.ecsv",
            )
            os.makedirs(os.path.dirname(audit_path), exist_ok=True)
            audit.write(audit_path, format="ascii.ecsv", overwrite=True)

        timings["native_audit_output"] = perf_counter() - stage_started
        cycle_finished = perf_counter()
        timings["postprocessing"] = cycle_finished - segmentation_finished
        # Include the tiny boundary/logging interval in preprocessing, so the
        # three top-level phases sum exactly to the per-image wall time.
        timings["preprocessing"] = segmentation_started - cycle_started
        timings["total"] = cycle_finished - cycle_started
        print_log(
            f"{context}: coordinate post-processing completed in {timings['postprocessing']:.3f} s"
        )
        print_log(f"{context}: cycle processing completed in {timings['total']:.3f} s")
        print_log(
            f"{context}: TIMING "
            + " ".join(f"{name}={value:.3f}s" for name, value in timings.items())
            + f" detections_measured={number_sources}"
        )
        del image_3d_aligned, image_3d, image_3d_0

        return output_table

    def segment_sources_3d_in_folder(self, data_path, dict_shifts_path, seg_params):
        """
        Fits sources in all files in root_folder

        Returns
        -------
        None

        """
        now = datetime.now()
        folder_started = perf_counter()

        # Reads list of parameters assigned upon Class initialization
        p = self.p
        print_dict(p)

        # Finds images to process
        files_folder = glob.glob(data_path + os.sep + "*.tif")
        self.current_param.find_files_to_process(files_folder)
        nb_imgs = len(self.current_param.files_to_process)
        print_log(f"$ Number of images to be processed: {nb_imgs}")

        # loads dicShifts with shifts for all rois and all labels
        self.dict_shifts, self.dict_shifts_available = load_alignment_dict(
            dict_shifts_path
        )

        # creates Table that will hold results
        output_table_global = new_localization_table()
        output_tables = []

        client = try_get_client()

        # loads reference fiducial image for this ROI
        self.filenames_to_process_list = [
            x
            for x in self.current_param.files_to_process
            if self.current_param.decode_file_parts(os.path.basename(x))["roi"]
            == self.roi
            and "RT"
            in self.current_param.decode_file_parts(os.path.basename(x))["cycle"]
        ]

        if self.single_file_to_process:
            self.filenames_to_process_list = [
                x
                for x in self.filenames_to_process_list
                if os.path.basename(x) == self.single_file_to_process
            ]
            if not self.filenames_to_process_list:
                raise SystemExit(
                    f"Requested file '{self.single_file_to_process}' was not found"
                    f" among the files to process in ROI [{self.roi}]."
                )

        n_files_to_process = len(self.filenames_to_process_list)
        print_log(f"$ Found {n_files_to_process} files in ROI [{self.roi}]")
        print_log(
            "$ [roi:cycle] {}".format(
                " | ".join(
                    [
                        str(
                            self.current_param.decode_file_parts(os.path.basename(x))[
                                "roi"
                            ]
                        )
                        + ":"
                        + str(
                            self.current_param.decode_file_parts(os.path.basename(x))[
                                "cycle"
                            ]
                        )
                        for x in self.filenames_to_process_list
                    ]
                )
            )
        )

        if client is None:
            self.inner_parallel_loop = True

            for file_index, filename_to_process in enumerate(
                self.filenames_to_process_list
            ):  # self.current_param.files_to_process):
                print_log(f"\n\n>>>Iteration: {file_index+1}/{n_files_to_process}<<<")

                output_tables.append(
                    self.segment_sources_3d_file(
                        filename_to_process, data_path, seg_params
                    )
                )
        else:
            self.inner_parallel_loop = False
            nb_workers = len(client.scheduler_info()["workers"])
            print_log(
                f"> Aligning {n_files_to_process} files using {nb_workers} workers..."
            )

            futures = [
                client.submit(self.segment_sources_3d_file, x, data_path, seg_params)
                for x in self.filenames_to_process_list
            ]

            output_tables = client.gather(futures)
            print_log(f" > Retrieving {len(output_tables)} results from cluster")

        # Merges Tables for different cycles and appends results Table to that of previous ROI
        export_started = perf_counter()
        output_table_global = vstack([output_table_global] + output_tables)

        print_log(f"$ localize_3d processing time: {datetime.now() - now}")

        # saves Table with all shifts in every iteration to avoid losing computed data
        output_table_global.write(
            self.output_filename,
            format="ascii.ecsv",
            overwrite=True,
        )
        print_log(
            f"[localize_3d] ROI={self.roi}: folder table aggregation/export completed in {perf_counter() - export_started:.3f} s"
        )
        print_log(
            f"[localize_3d] ROI={self.roi}: total folder processing completed in {perf_counter() - folder_started:.3f} s"
        )

    def segment_sources_3d(
        self,
        data_path,
        dict_shifts_path,
        params: SegmentationParams,
        single_file_to_process: Optional[str] = None,
    ):
        """
        runs 3D fitting routine in root_folder

        Returns
        -------
        None

        """
        session_name = "localize_3d"

        # processes folders and files

        print_session_name(session_name)
        write_string_to_file(
            self.current_param.param_dict["fileNameMD"],
            f"## {session_name}\n",
            "a",
        )

        # creates output folders and filenames
        self.single_file_to_process = single_file_to_process
        output_file_prefix = params.outputFile
        if self.single_file_to_process:
            base_name = os.path.splitext(os.path.basename(self.single_file_to_process))[
                0
            ]
            output_file_prefix = f"{output_file_prefix}_{base_name}"

        self.output_filename = (
            data_path
            + os.sep
            + params.localize_3d_folder
            + os.sep
            + "data"
            + os.sep
            + output_file_prefix
            + "_3D_barcode.ecsv"
        )

        print_log(f"> Processing Folder: {data_path}")

        self.segment_sources_3d_in_folder(data_path, dict_shifts_path, params)

        print_log(f"$ segmentedObjects run in {data_path} finished")

        return 0


##########################################
# FUNCTIONS
##########################################


def get_mask_properties(
    segmented_image_3d, image_3d_aligned, threshold=10, n_tolerance=1000
):
    """
    get object properties from labeled image and formats
    centroids in NPY array

    Parameters
    ----------
    segmented_image_3d : numpy.ndarray
        labeled 3D image.
    image_3d_aligned : numpy.ndarray
        pre-processed 3D image.

    Returns
    -------
    spots : numpy.ndarray
        list of spots with the format: zyx

    """

    # gets object properties
    properties = regionprops(segmented_image_3d, intensity_image=image_3d_aligned)

    if len(properties) > 0:
        # selects n_tolerance brightest spots and keeps only these for further processing
        peak0 = [region.intensity_max for region in properties]

        peak_list = peak0.copy()
        peak_list.sort()

        if n_tolerance == "None":
            last2keep = len(peak_list)
        else:
            last2keep = np.min([n_tolerance, len(peak_list)])

        highest_peak_value = peak_list[-last2keep]
        selection = list(np.nonzero(peak0 > highest_peak_value)[0])

        # attributes properties using the brightests spots selected
        peak = [peak0[x] for x in selection]
        centroids = [properties[x].centroid_weighted for x in selection]
        sharpness = [
            float(properties[x].area_filled / properties[x].area_bbox)
            for x in selection
        ]
        roundness1 = [properties[x].equivalent_diameter_area for x in selection]

        roundness2 = [properties[x].extent for x in selection]
        npix = [properties[x].area for x in selection]
        sky = [0.0 for x in selection]

        flux = [100 * value / threshold for value in peak]

        mag = [-2.5 * np.log10(x) for x in flux]  # -2.5 log10(flux)

        # converts centroids to spot coordinates for bigfish to run 3D gaussian fits
        z = [x[0] for x in centroids]
        y = [x[1] for x in centroids]
        x = [x[2] for x in centroids]

        spots = np.zeros((len(z), 3))
        spots[:, 0] = z
        spots[:, 1] = y
        spots[:, 2] = x
        spots = spots.astype("int64")

        return (
            spots,
            sharpness,
            roundness1,
            roundness2,
            npix,
            sky,
            peak,
            flux,
            mag,
        )
    else:
        # creates output lists to return
        return [], [], [], [], [], [], [], [], []


def _safe_region_axis_lengths(region):
    """Return finite 3D region axis lengths, falling back for degenerate objects.

    scikit-image derives axis lengths from inertia-tensor eigenvalues. Very
    small, flat, or numerically degenerate 3D labels can produce a slightly
    negative value inside the square-root used for ``axis_minor_length`` or
    ``axis_major_length``, which raises ``ValueError: math domain error``.
    Treat those labels as valid detections but mark their unavailable axis
    length as 0 so downstream roundness/elongation metrics remain safe.
    """

    try:
        minor_axis = region.axis_minor_length
    except ValueError:
        print_log(
            f"$ Warning: could not compute minor axis length for label "
            f"{region.label}; using 0. This usually indicates a degenerate "
            "or very small 3D object."
        )
        minor_axis = 0

    try:
        major_axis = region.axis_major_length
    except ValueError:
        print_log(
            f"$ Warning: could not compute major axis length for label "
            f"{region.label}; using 0. This usually indicates a degenerate "
            "or very small 3D object."
        )
        major_axis = 0

    if not np.isfinite(minor_axis) or minor_axis < 0:
        minor_axis = 0
    if not np.isfinite(major_axis) or major_axis < 0:
        major_axis = 0

    return minor_axis, major_axis


def get_mask_properties_advanced(segmented_image_3d, image_3d_aligned):
    """
    Extract shape and position features from 3D labeled objects.

    Parameters
    ----------
    segmented_image_3d : numpy.ndarray
        Labeled 3D segmentation.
    image_3d_aligned : numpy.ndarray
        Intensity image.

    Returns
    -------
    astropy.table.Table
        One row per object with centroid, bbox, area, and shape metrics.
    """

    properties = regionprops(segmented_image_3d, intensity_image=image_3d_aligned)

    if len(properties) == 0:
        return Table(
            names=[
                "z",
                "y",
                "x",
                "z_min",
                "y_min",
                "x_min",
                "z_max",
                "y_max",
                "x_max",
                "area",
                "minor_axis_length",
                "major_axis_length",
                "elongation",
            ],
            rows=[],
        )

    centroids = [region.centroid_weighted for region in properties]

    bbox = [p.bbox for p in properties]
    area = [p.area for p in properties]
    minor_axis_length = []
    major_axis_length = []

    for prop in properties:
        minor_axis, major_axis = _safe_region_axis_lengths(prop)
        minor_axis_length.append(minor_axis)
        major_axis_length.append(major_axis)

    elongation = [
        major_axis_length[i] / minor_axis_length[i] if minor_axis_length[i] > 0 else 0
        for i in range(len(properties))
    ]

    mask_properties = Table(
        {
            "z": [c[0] for c in centroids],
            "y": [c[1] for c in centroids],
            "x": [c[2] for c in centroids],
            "z_min": [b[0] for b in bbox],
            "y_min": [b[1] for b in bbox],
            "x_min": [b[2] for b in bbox],
            "z_max": [b[3] for b in bbox],
            "y_max": [b[4] for b in bbox],
            "x_max": [b[5] for b in bbox],
            "area": area,
            "minor_axis_length": minor_axis_length,
            "major_axis_length": major_axis_length,
            "elongation": elongation,
        }
    )

    return spot_quality_metrics(image_3d_aligned, mask_properties)


def spot_quality_metrics(image_3d_aligned, mask_properties, return_indices=False):
    """
    Compute intensity and quality metrics for each segmented spot.

    Metrics include:
    - SNR
    - Mean spot intensity
    - Spot pixel fraction
    - Patch skewness
    - Patch size
    - Object classification (spot/background)

    Parameters
    ----------
    image_3d_aligned : numpy.ndarray or str
        3D image or path to numpy file.
    mask_properties : astropy.table.Table or pandas.DataFrame
        Spot properties (bbox, centroid).

    Returns
    -------
    tuple
            (spots,
            snr_list,
            spot_pixel_percentage,
            mean_intensity_list,
            skew_list,
            patch_size,
            type_object,
            flux,
            roundness)
    """

    mask_properties = mask_properties.to_pandas()
    retained_indices = []

    snr_list = []
    spot_pixel_percentage = []
    mean_intensity_list = []
    object_count_list = []
    skew_list = []
    patch_size = []
    xmin, xmax = [], []
    ymin, ymax = [], []
    zmin, zmax = [], []
    roundness = []
    spot_x, spot_y, spot_z = [], [], []
    number_skipped_spots_window_size = 0
    number_skipped_spots_centroid_nan = 0

    xy_min_window_size = 5  # minimum size of the patch to compute metrics in xy
    z_min_window_size = 5  # minimum size of the patch to compute metrics in z

    if len(mask_properties) > 0:

        for idx, row in mask_properties.iterrows():

            # Extract the local 3D patch using the bounding box coordinates
            y_min, y_max = round(row["y_min"]), round(row["y_max"])
            x_min, x_max = round(row["x_min"]), round(row["x_max"])
            z_min, z_max = round(row["z_min"]), round(row["z_max"])

            # does not calculate metrices for patches that are too small in XY
            window_size = np.array([(z_max - z_min), (y_max - y_min), (x_max - x_min)])

            if (
                np.any(window_size[1:] < xy_min_window_size)
                or window_size[0] < z_min_window_size
                or np.any(np.isnan([row["x"], row["y"], row["z"]]))
            ):
                print_log(
                    f"$ Skipping spot at (z,y,x)=({row['z']:.2f},{row['y']:.2f},{row['x']:.2f}) "
                    f"with window size (z,y,x)=({window_size[0]},{window_size[1]},{window_size[2]})"
                )
                number_skipped_spots_window_size += 1
                continue

            x_int = int(round(row["x"]))
            y_int = int(round(row["y"]))
            z_int = int(round(row["z"]))

            if np.any(
                [
                    x_int < x_min,
                    x_int >= x_max,
                    y_int < y_min,
                    y_int >= y_max,
                    z_int < z_min,
                    z_int >= z_max,
                ]
            ):
                number_skipped_spots_centroid_nan += 1
                continue

            # If we reach this point, the spot is valid and we can compute its metrics

            # Convert global coordinates into local patch coordinates
            z_local = z_int - z_min
            y_local = y_int - y_min
            x_local = x_int - x_min

            # will save the spots that passed the tests above only, the others are removed from the lists
            retained_indices.append(idx)
            xmin.append(x_min)
            xmax.append(x_max)
            ymin.append(y_min)
            ymax.append(y_max)
            zmin.append(z_min)
            zmax.append(z_max)
            spot_x.append(x_int)
            spot_y.append(y_int)
            spot_z.append(z_int)

            roundness.append(row["elongation"])

            patch = image_3d_aligned[z_min:z_max, y_min:y_max, x_min:x_max]
            patch_size.append(round((patch.size)))

            # Segment the patch using Otsu thresholding
            threshold = threshold_otsu(patch)
            mask_spot = patch > threshold

            # Compute signal-to-noise (SNR) ratio using the local background
            background = patch[patch <= threshold]

            if background.size == 0 or np.std(background) == 0:
                snr_list.append(np.nan)
            else:
                I_spot = image_3d_aligned[z_int, y_int, x_int]
                snr = (I_spot - np.mean(background)) / np.std(background)
                snr_list.append(snr)

            # Identify connected components inside the segmented patch
            labeled_mask = label(mask_spot)
            regions = regionprops(labeled_mask)
            object_count_list.append(len(regions))

            # Check if the spot coordinates are within the bounds of the labeled mask
            label_at_point = labeled_mask[z_local, y_local, x_local]

            if label_at_point == 0:
                spot_pixel_percentage.append(np.nan)
                mean_intensity_list.append(np.nan)
            else:
                region = next(r for r in regions if r.label == label_at_point)

                # Compute spot size and mean intensity
                spot_pixel_percentage.append(region.area / patch.size * 100)

                mean_intensity_list.append(
                    round(np.mean(patch[labeled_mask == region.label]))
                )

            # Compute intensity distribution asymmetry
            skew_list.append(skew(patch.ravel()))

        print(
            f"Number of skipped spots (window size): {number_skipped_spots_window_size}"
        )
        print(
            f"Number of skipped spots (centroid NaN): {number_skipped_spots_centroid_nan}"
        )

        # Classify each patch as a spot or background
        type_object = [1 if not np.isnan(v) else 0 for v in spot_pixel_percentage]

        # assigns spot coordinates to a numpy array for downstream processing
        spots = np.zeros((len(spot_z), 3), dtype=np.int64)
        spots[:, 0] = np.array(spot_z).round().astype(int)
        spots[:, 1] = np.array(spot_y).round().astype(int)
        spots[:, 2] = np.array(spot_x).round().astype(int)

        # spots = np.zeros((len(mask_properties), 3), dtype=np.int64)

        # spots[:, 0] = mask_properties["z"].round().astype(int)
        # spots[:, 1] = mask_properties["y"].round().astype(int)
        # spots[:, 2] = mask_properties["x"].round().astype(int)

        flux = snr_list

        result = (
            spots,
            snr_list,
            spot_pixel_percentage,
            mean_intensity_list,
            skew_list,
            patch_size,
            type_object,
            flux,
            roundness,
        )
        return (
            (result, np.asarray(retained_indices, dtype=int))
            if return_indices
            else result
        )

    else:
        result = ([], [], [], [], [], [], [], [], [])
        return (result, np.empty(0, dtype=int)) if return_indices else result


def new_localization_table():
    """Append the probability field when using a pre-update traceratops build."""
    table = create_output_table()
    if "spotiflow_probability" not in table.colnames:
        table["spotiflow_probability"] = np.full(len(table), np.nan, dtype=np.float32)
    return table


def measure_point_detections(points, image, p):
    """Measure patches at native points, carrying indices through every rejection.

    Shape describes the local Otsu component containing the detection. Native
    coordinates seed fitting; rounded positions are used only for image sampling.
    """
    radii = p.get("spotiflow", {}).get("window_radius")
    if radii is None:
        radii = [
            max(2, int(np.ceil(2 * p["psf_z"] / p["voxel_size_z"]))),
            max(2, int(np.ceil(2 * p["psf_yx"] / p["voxel_size_yx"]))),
            max(2, int(np.ceil(2 * p["psf_yx"] / p["voxel_size_yx"]))),
        ]
    if (
        not isinstance(radii, (list, tuple))
        or len(radii) != 3
        or any(
            isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 2
            for v in radii
        )
    ):
        raise ValueError(
            "spotiflow.window_radius must contain three integers >= 2 (ZYX pixels)"
        )
    rows = []
    for point in points:
        center = np.rint(point).astype(int)
        lower = np.maximum(0, center - radii)
        upper = np.minimum(image.shape, center + np.asarray(radii) + 1)
        elongation = np.nan
        if (
            np.all(center >= 0)
            and np.all(center < image.shape)
            and np.all(upper - lower >= 5)
        ):
            patch = image[tuple(slice(a, b) for a, b in zip(lower, upper))]
            components = label(patch > threshold_otsu(patch.ravel()))
            component = components[tuple(center - lower)]
            if component:
                region = regionprops((components == component).astype(int))[0]
                minor, major = _safe_region_axis_lengths(region)
                elongation = major / minor if minor > 0 else 0
        z, y, x = point
        rows.append((z, y, x, *lower, *upper, elongation))
    properties = Table(
        rows=rows,
        names=(
            "z",
            "y",
            "x",
            "z_min",
            "y_min",
            "x_min",
            "z_max",
            "y_max",
            "x_max",
            "elongation",
        ),
        dtype=[float] * 10,
    )
    metrics, kept = spot_quality_metrics(image, properties, return_indices=True)
    metrics = list(metrics)
    metrics[0] = points[kept].copy()  # preserve learned subpixel seed coordinates
    return tuple(metrics), kept
