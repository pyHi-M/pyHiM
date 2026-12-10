#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Check the non regression of Localize3D feature"""

import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
from astropy.table import Table
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from core.data_manager import extract_files

# sys.path.append("..")
from pyHiM import main
from tests.testing_tools.comparison import (
    compare_ecsv_files,
    compare_line_by_line,
    compare_npy_files,
    image_pixel_differences,
)

# Build a temporary directory
tmp_dir = tempfile.TemporaryDirectory()
# Define a "localize_3d" directory inside the temp dir
tmp_localize_3d_in = os.path.join(tmp_dir.name, "localize_3d")
# Copy the modes & IN/OUT structure for localize_3d inside the "localize_3d" temp dir
shutil.copytree("pyhim-small-dataset/localize_3d/IN", tmp_localize_3d_in)


def template_test_localize_3d(mode: str):
    """Check Localize3D feature with all possibilities"""
    inputs = os.path.join(tmp_localize_3d_in, mode)
    main(["-F", inputs, "-C", "localize_3d"])
    generated_align_images = os.path.join(inputs, "localize_3d")
    reference_outputs = f"pyhim-small-dataset/localize_3d/OUT/{mode}/segmentedObjects/"
    generated_files = extract_files(generated_align_images)
    reference_files = extract_files(reference_outputs)
    assert len(generated_files) == len(reference_files)
    for filepath, short_filename, extension in generated_files:
        if "data" in filepath.split(os.sep):
            filename = f"data{os.sep}{short_filename}.{extension}"
        else:
            filename = f"{short_filename}.{extension}"
        tmp_file = os.path.join(generated_align_images, filename)
        out_file = os.path.join(reference_outputs, filename)
        assert os.path.exists(out_file)
        if extension == "npy":
            assert compare_npy_files(tmp_file, out_file)
        elif extension == "png":
            assert image_pixel_differences(tmp_file, out_file)
        elif extension == "json":
            assert compare_line_by_line(tmp_file, out_file)
        elif extension == "dat":
            assert compare_line_by_line(
                tmp_file,
                out_file,
                line_start=len("e5c550de-d381-4b63-99d3-736ca7e549d9"),
                shuffled_lines=True,
            )
        elif extension == "table":
            assert compare_ecsv_files(tmp_file, out_file)
        else:
            raise ValueError(f"Extension file UNRECOGNIZED: {filepath}")


def _check_stardist_localizations(tmp_path, mode):
    inputs = tmp_path / mode
    shutil.copytree(f"pyhim-small-dataset/localize_3d/IN/{mode}", inputs)
    main(["-F", str(inputs), "-C", "localize_3d"])

    output = inputs / "localize_3d"
    spots = Table.read(
        output / "data/segmentedObjects_3D_barcode.ecsv", format="ascii.ecsv"
    )
    fixture = Path(__file__).with_name("fixtures") / "localize_3d"
    reference = Table.read(fixture / f"{mode}_centroids.ecsv")
    assert spots.colnames == [
        "Buid",
        "ROI #",
        "CellID #",
        "Barcode #",
        "id",
        "zcentroid",
        "xcentroid",
        "ycentroid",
        "snr",
        "spot_pixel_percentage",
        "skew",
        "patch_size",
        "object_class",
        "mean_intensity",
        "flux",
        "roundness",
    ]
    reference_groups = reference.group_by(["ROI #", "Barcode #"]).groups
    assert set(zip(spots["ROI #"], spots["Barcode #"])) == set(
        zip(reference_groups.keys["ROI #"], reference_groups.keys["Barcode #"])
    )

    # Check both missed reference spots and extra detections in each group.
    minimum_match_fraction = 0.95
    for group in reference_groups:
        roi, barcode = group["ROI #"][0], group["Barcode #"][0]
        selected = spots[(spots["ROI #"] == roi) & (spots["Barcode #"] == barcode)]

        axes = ["zcentroid", "xcentroid", "ycentroid"]
        actual = np.column_stack([selected[axis] for axis in axes])
        expected = np.column_stack([group[axis] for axis in axes])
        assert np.isfinite(
            actual
        ).all(), f"Non-finite centroid for ROI {roi}, barcode {barcode}"
        # Maximize the number of one-to-one matches within 0.1 voxel per axis.
        within_tolerance = cdist(actual, expected, metric="chebyshev") <= 0.1
        actual_order, expected_order = linear_sum_assignment(~within_tolerance)
        match_count = np.count_nonzero(within_tolerance[actual_order, expected_order])
        assert match_count >= minimum_match_fraction * max(
            len(actual), len(expected)
        ), (
            f"ROI {roi}, barcode {barcode} matched {match_count} spots within 0.1 voxel "
            f"per axis, with {len(expected) - match_count} missed reference spots and "
            f"{len(actual) - match_count} extra detections. "
            f"Expected at least {minimum_match_fraction:.0%} coverage of each table."
        )

    plots = {path.name for path in output.glob("*.png")}
    assert plots == {
        f"{path.name}_3DimageNlocalizations.png" for path in inputs.glob("*.tif")
    }
    for name in plots:
        with Image.open(output / name) as plot:
            assert plot.format == "PNG"
            plot.verify()


def test_full_stack_stardist(tmp_path):
    _check_stardist_localizations(tmp_path, "full_stack_stardist")


def test_reduce_planes_stardist(tmp_path):
    _check_stardist_localizations(tmp_path, "reduce_planes_stardist")


def test_reduce_planes_thresholding():
    template_test_localize_3d("reduce_planes_thresholding")
