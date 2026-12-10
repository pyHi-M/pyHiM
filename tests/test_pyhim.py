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


def test_register_global(tmp_path):
    """Check register_global independently of projection test order."""
    inputs = tmp_path / "inputs"
    shutil.copytree("pyhim-small-dataset/resources/small_dataset/IN", inputs)
    shutil.copytree(
        "pyhim-small-dataset/resources/small_dataset/OUT/makeProjections/data",
        inputs / "zProject" / "data",
    )
    main(["-F", str(inputs), "-C", "register_global"])
    assert (inputs / "alignImages" / "Shifts_barplot.png").is_file()
    assert not (inputs / "register_global").exists()
    tmp_align_images = inputs / "alignImages" / "data"
    reference = Path(__file__).parent / "fixtures/register_global"
    with np.load(reference / "arrays.npz") as expected:
        expected_names = {f"{name}.npy" for name in expected.files}
        image_signatures = json.loads(
            (reference / "registered_images.json").read_text()
        )
        expected_names.update(f"{name}.npy" for name in image_signatures)
        expected_names.update({"alignImages.json", "alignImages.ecsv"})
        assert {p.name for p in tmp_align_images.iterdir()} == expected_names
        for name in expected.files:
            np.testing.assert_allclose(
                np.load(tmp_align_images / f"{name}.npy"),
                expected[name],
                rtol=1e-6,
                atol=1e-7,
                err_msg=name,
            )
    for name, signature in image_signatures.items():
        image = np.load(tmp_align_images / f"{name}.npy")
        assert list(image.shape) == signature["shape"]
        assert str(image.dtype) == signature["dtype"]
        assert hashlib.sha256(image.tobytes()).hexdigest() == signature["sha256"], name
    assert compare_line_by_line(
        tmp_align_images / "alignImages.json", reference / "alignImages.json"
    )
    assert compare_ecsv_files(
        tmp_align_images / "alignImages.ecsv",
        reference / "alignImages.ecsv",
        shuffled_lines=True,
    )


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


def test_segment_masks_3d():
    """Check mask_3d"""
    main(["-F", tmp_small_inputs, "-C", "mask_3d"])
    tmp_segmented_objects = os.path.join(tmp_small_inputs, "segmentedObjects/data")
    out_segmented_objects = (
        "pyhim-small-dataset/resources/small_dataset/OUT/segmentMasks3D/data"
    )
    out_files = extract_files(out_segmented_objects)
    assert len(out_files) > 0
    for _, short_filename, extension in out_files:
        filename = short_filename + "." + extension
        tmp_file = os.path.join(tmp_segmented_objects, filename)
        out_file = os.path.join(out_segmented_objects, filename)
        assert compare_npy_files(tmp_file, out_file)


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


def test_build_matrix():
    """Check build_matrix"""
    main(["-F", tmp_traces_inputs, "-C", "build_matrix"])
    tmp_builds_pwd_matrix = os.path.join(tmp_traces_inputs, "buildsPWDmatrix/data")
    out_builds_pwd_matrix = (
        "pyhim-small-dataset/resources/traces_dataset/OUT/build_matrix/data"
    )
    out_files = extract_files(out_builds_pwd_matrix)
    assert len(out_files) > 0
    for _, short_filename, extension in out_files:
        filename = short_filename + "." + extension
        tmp_file = os.path.join(tmp_builds_pwd_matrix, filename)
        out_file = os.path.join(out_builds_pwd_matrix, filename)
        if extension == "npy":
            assert compare_npy_files(tmp_file, out_file, shuffled_plans=True)
        elif extension == "ecsv":
            assert compare_line_by_line(tmp_file, out_file)
