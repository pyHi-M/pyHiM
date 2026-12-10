#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Check the non regression of modules called inside the jupyter notebook on pyHiM documentation"""

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
from astropy.table import Table
from PIL import Image
from scipy.ndimage import shift
from traceratops.core.build_matrix import BuildMatrix

from core.data_manager import extract_files

# sys.path.append("..")
from pyHiM import main
from tests.testing_tools.comparison import (
    compare_ecsv_files,
    compare_line_by_line,
    compare_npy_files,
)

# build a temporary directory
tmp_dir = tempfile.TemporaryDirectory()
tmp_resources = os.path.join(tmp_dir.name, "resources")
shutil.copytree("pyhim-small-dataset/resources", tmp_resources)
tmp_small_inputs = os.path.join(tmp_resources, "small_dataset/IN")
tmp_traces_inputs = os.path.join(tmp_resources, "traces_dataset/IN")


def test_make_projections():
    """Check 'project'"""
    main(["-F", tmp_small_inputs, "-C", "project"])
    tmp_z_project = os.path.join(tmp_small_inputs, "zProject/data")
    out_z_project = (
        "pyhim-small-dataset/resources/small_dataset/OUT/makeProjections/data"
    )
    out_files = extract_files(out_z_project)
    assert len(out_files) > 0
    for _, short_filename, extension in out_files:
        filename = short_filename + "." + extension
        tmp_file = os.path.join(tmp_z_project, filename)
        out_file = os.path.join(out_z_project, filename)
        assert compare_npy_files(tmp_file, out_file)

def test_register_global():
    """Check the shifts and their application to the projected barcode images."""
    main(["-F", tmp_small_inputs, "-C", "project"])
    main(["-F", tmp_small_inputs, "-C", "register_global"])

    inputs = Path(tmp_small_inputs)
    registration = inputs / "alignImages"
    data = registration / "data"
    reference_path = Path(
        "pyhim-small-dataset/resources/small_dataset/OUT/alignImages/data/shifts.json"
    )
    reference_shifts = json.loads(reference_path.read_text())["ROI:005"]
    shifts = json.loads((data / "alignImages.json").read_text())
    assert shifts.keys() == {"ROI:005"}
    roi_shifts = shifts["ROI:005"]
    assert roi_shifts.keys() == {"DAPI", "RT26", "RT27"}
    np.testing.assert_array_equal(roi_shifts["RT26"], [0, 0, 0])
    for cycle, expected in reference_shifts.items():
        # The current block registration differs slightly from the historical shifts.
        np.testing.assert_allclose(roi_shifts[cycle], [0, *expected], atol=0.5, rtol=0)

    fiducials = {"DAPI": "ch01", "RT26": "ch00", "RT27": "ch00"}
    table = Table.read(data / "alignImages.ecsv")
    reference_file = "scan_001_RT26_005_ROI_converted_decon_ch00.tif"
    assert len(table) == len(fiducials)
    assert set(table["reference file"]) == {reference_file}
    assert set(table["aligned file"]) == {
        f"scan_001_{cycle}_005_ROI_converted_decon_{channel}.tif"
        for cycle, channel in fiducials.items()
    }
    for row in table:
        cycle = row["aligned file"].split("_")[2]
        np.testing.assert_allclose(
            [row["shift_x"], row["shift_y"]], roi_shifts[cycle][1:], atol=1e-5, rtol=0
        )

    for image in inputs.glob("*.tif"):
        cycle = image.stem.split("_")[2]
        projected = np.load(inputs / "zProject/data" / f"{image.stem}_2d.npy")
        registered = np.load(data / f"{image.stem}_2d_registered.npy")
        assert registered.shape == projected.shape
        assert np.isfinite(registered).all()
        if image.stem.endswith(fiducials[cycle]):
            for metric in ("errorAlignmentBlockMap", "rmsBlockMap"):
                assert np.load(data / f"{image.stem}_{metric}.npy").shape == (4, 4)
        else:
            np.testing.assert_allclose(
                registered, shift(projected, roi_shifts[cycle][1:])
            )

    with Image.open(registration / "Shifts_barplot.png") as plot:
        plot.verify()


def test_align_images_3d(tmp_path):
    """Check register_local independently of global-registration test order."""
    inputs = tmp_path / "inputs"
    shutil.copytree("pyhim-small-dataset/resources/small_dataset/IN", inputs)
    alignment_data = inputs / "alignImages" / "data"
    alignment_data.mkdir(parents=True, exist_ok=True)
    # Local registration requires the previously computed global XY shifts.
    shutil.copyfile(
        "pyhim-small-dataset/resources/small_dataset/OUT/alignImages/data/shifts.json",
        alignment_data / "alignImages.json",
    )
    main(["-F", str(inputs), "-C", "register_local"])
    actual = Table.read(alignment_data / "alignImages_block3D.ecsv")
    expected = Table.read(
        Path(__file__).parent / "fixtures/register_local/alignImages_block3D.ecsv"
    )
    assert actual.colnames == expected.colnames
    assert len(actual) == len(expected)
    for table in (actual, expected):
        table.sort(["aligned file", "block_i", "block_j"])
    for column in actual.colnames:
        if actual[column].dtype.kind == "f":
            np.testing.assert_allclose(
                actual[column],
                expected[column],
                rtol=1e-6,
                atol=1e-7,
                err_msg=column,
            )
        else:
            np.testing.assert_array_equal(actual[column], expected[column])


def test_segment_masks_3d(tmp_path):
    """Check the registered 3D mask regions against the reference volume."""
    dataset = Path("pyhim-small-dataset/resources/small_dataset")
    inputs = tmp_path / "inputs"
    shutil.copytree(dataset / "IN", inputs)
    shifts = inputs / "alignImages/data"
    shifts.mkdir(parents=True)
    shutil.copyfile(
        dataset / "OUT/alignImages/data/shifts.json", shifts / "alignImages.json"
    )
    main(["-F", str(inputs), "-C", "mask_3d"])

    filename = "scan_001_DAPI_005_ROI_converted_decon_ch00_3Dmasks.npy"
    actual = np.load(inputs / "segmentedObjects/data" / filename)
    reference = np.load(dataset / "OUT/segmentMasks3D/data" / filename)
    assert actual.shape == reference.shape
    np.testing.assert_array_equal(actual == 0, reference == 0)

    # Region IDs can be assigned in a different order. Compare their voxel sets.
    actual_labels, first_voxels = np.unique(actual, return_index=True)
    reference_labels = reference.ravel()[first_voxels]
    assert len(np.unique(reference_labels)) == len(actual_labels)
    np.testing.assert_array_equal(
        reference_labels[np.searchsorted(actual_labels, actual)], reference
    )


# TODO: Find a way to test this module
# def test_segment_sources_3d():
#     """Check localize_3d"""
#     main(["-F", tmp_small_inputs, "-C", "localize_3d"])
#     tmp_segmented_objects = os.path.join(tmp_small_inputs, "segmentedObjects")
#     out_segmented_objects = "pyhim-small-dataset/resources/small_dataset/OUT/segmentSources3D/"
#     out_files = extract_files(out_segmented_objects)
#     assert len(out_files) > 0
#     for _, short_filename, extension in out_files:
#         filename = short_filename + "." + extension
#         tmp_file = os.path.join(tmp_segmented_objects, filename)
#         out_file = os.path.join(out_segmented_objects, filename)
#         assert compare_ecsv_files(tmp_file, out_file,columns_to_remove= ["Buid","id"], shuffled_lines=True)


def test_build_traces(tmp_path, monkeypatch):
    """Check build_traces using the current ECSV localization filename."""
    inputs = tmp_path / "inputs"
    shutil.copytree("pyhim-small-dataset/resources/traces_dataset/IN", inputs)
    # The external dataset predates the localization filename migration.
    legacy_table = inputs / "segmentedObjects/data/segmentedObjects_3D_barcode.dat"
    legacy_table.rename(legacy_table.with_suffix(".ecsv"))
    # This test checks trace tables; avoid rendering thousands of diagnostic traces.
    monkeypatch.setattr(
        "matrixOperations.build_traces.ChromatinTraceTable.plots_traces",
        lambda *args, **kwargs: None,
    )
    main(["-F", str(inputs), "-C", "build_traces"])
    tmp_builds_pwd_matrix = inputs / "buildsPWDmatrix" / "data"
    out_builds_pwd_matrix = (
        "pyhim-small-dataset/resources/traces_dataset/OUT/build_traces/data"
    )
    out_files = extract_files(out_builds_pwd_matrix)
    assert len(out_files) > 0
    for _, short_filename, extension in out_files:
        filename = short_filename + "." + extension
        tmp_file = os.path.join(tmp_builds_pwd_matrix, filename)
        out_file = os.path.join(out_builds_pwd_matrix, filename)
        assert compare_ecsv_files(tmp_file, out_file, columns_to_remove=["Trace_ID"])
        # UUIDs vary, but the partition of spots into traces must stay identical.
        memberships = []
        for path in (tmp_file, out_file):
            table = Table.read(path, format="ascii.ecsv")
            memberships.append(
                sorted(
                    tuple(sorted(group["Spot_ID"]))
                    for group in table.group_by("Trace_ID").groups
                )
            )
        assert memberships[0] == memberships[1]


def _sorted_trace_planes(matrix):
    planes = np.moveaxis(matrix, -1, 0).reshape(matrix.shape[-1], -1)
    return planes[np.lexsort(planes.T)]


def test_build_matrix(tmp_path, monkeypatch):
    """Check build_matrix"""
    # This test checks the saved matrices and barcode list.
    monkeypatch.setattr(BuildMatrix, "plots_all_matrices", lambda *args, **kwargs: None)
    traces_dataset = "pyhim-small-dataset/resources/traces_dataset"
    shutil.copyfile(
        f"{traces_dataset}/IN/parameters.json", tmp_path / "parameters.json"
    )
    tmp_builds_pwd_matrix = tmp_path / "buildsPWDmatrix/data"
    shutil.copytree(
        f"{traces_dataset}/OUT/build_traces/data",
        tmp_builds_pwd_matrix,
    )
    main(["-F", str(tmp_path), "-C", "build_matrix"])
    out_builds_pwd_matrix = f"{traces_dataset}/OUT/build_matrix/data"
    out_files = extract_files(out_builds_pwd_matrix)
    assert len(out_files) > 0
    for _, short_filename, extension in out_files:
        filename = short_filename + "." + extension
        tmp_file = os.path.join(tmp_builds_pwd_matrix, filename)
        out_file = os.path.join(out_builds_pwd_matrix, filename)
        if filename.endswith("_PWDscMatrix.npy"):
            actual = np.load(tmp_file)
            expected = np.load(out_file)
            assert actual.shape == expected.shape
            # Trace order is incidental, but each plane and its multiplicity matter.
            np.testing.assert_allclose(
                _sorted_trace_planes(actual),
                _sorted_trace_planes(expected),
                rtol=1e-10,
                atol=1e-12,
                equal_nan=True,
                err_msg=filename,
            )
        elif extension == "npy":
            np.testing.assert_array_equal(np.load(tmp_file), np.load(out_file))
        elif extension == "ecsv":
            assert compare_line_by_line(tmp_file, out_file)
