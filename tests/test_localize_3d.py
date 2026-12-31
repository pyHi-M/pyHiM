#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Check the non regression of Localize3D feature"""

import multiprocessing
import shutil
from pathlib import Path

import numpy as np
from astropy.table import Table
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from pyHiM import main


def _check_localizations_3d(tmp_path, mode):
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
        "spotiflow_probability",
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
        thresholding = mode == "reduce_planes_thresholding"
        tolerance = 1.0 if thresholding else 0.1
        within_tolerance = cdist(actual, expected, metric="chebyshev") <= tolerance
        actual_order, expected_order = linear_sum_assignment(~within_tolerance)
        match_count = np.count_nonzero(within_tolerance[actual_order, expected_order])
        if thresholding:
            # Thresholding can split a spot into several nearby fitted centroids.
            # Require a distinct match for each reference and reject distant extras.
            assert match_count == len(expected), (
                f"ROI {roi}, barcode {barcode}: matched {match_count} of "
                f"{len(expected)} reference spots within one voxel per axis."
            )
            assert within_tolerance.any(axis=1).all(), (
                f"ROI {roi}, barcode {barcode}: detections outside the reference "
                "neighborhoods."
            )
            continue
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
    _check_localizations_3d(tmp_path, "full_stack_stardist")


def test_reduce_planes_stardist(tmp_path):
    _check_localizations_3d(tmp_path, "reduce_planes_stardist")


def test_reduce_planes_thresholding(tmp_path, monkeypatch):
    # Exercise the CPU count that previously split the distance transform
    # into chunks and dropped an RT26 spot.
    monkeypatch.setattr(multiprocessing, "cpu_count", lambda: 64)
    _check_localizations_3d(tmp_path, "reduce_planes_thresholding")
