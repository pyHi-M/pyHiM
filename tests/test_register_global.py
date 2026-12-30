#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Check the non regression of RegisterGlobal feature
"""

import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
from astropy.table import Table
from PIL import Image
from scipy.ndimage import shift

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
# Define a "register_global" directory inside the temp dir
tmp_register_global_in = os.path.join(tmp_dir.name, "register_global")
# Copy the modes & IN/OUT structure for register_global inside the "register_global" temp dir
shutil.copytree("pyhim-small-dataset/register_global/IN", tmp_register_global_in)


def template_test_register_global(mode: str):
    """Check RegisterGlobal feature with all possibilities"""
    inputs = os.path.join(tmp_register_global_in, mode)
    main(["-F", inputs, "-C", "register_global"])
    generated_align_images = os.path.join(inputs, "register_global")
    reference_outputs = f"pyhim-small-dataset/register_global/OUT/{mode}/alignImages/"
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
        elif extension == "table":
            assert compare_ecsv_files(tmp_file, out_file)
        else:
            raise ValueError(f"Extension file UNRECOGNIZED: {filepath}")


def test_global_alignement(tmp_path):
    """Check global registration in an isolated copy of the input dataset."""
    inputs = tmp_path / "inputs"
    shutil.copytree("pyhim-small-dataset/register_global/IN/global", inputs)
    main(["-F", str(inputs), "-C", "register_global"])
    generated = inputs / "register_global"
    reference = Path(__file__).parent / "fixtures/register_global_global"
    manifest = json.loads((reference / "manifest.json").read_text())
    assert {
        str(path.relative_to(generated))
        for path in generated.rglob("*")
        if path.is_file()
    } == set(manifest)
    for filename, signature in manifest.items():
        path = generated / filename
        if path.suffix == ".npy":
            image = np.load(path)
            assert list(image.shape) == signature["shape"]
            assert str(image.dtype) == signature["dtype"]
            for tile in signature["tiles"]:
                with np.load(reference / tile["path"]) as data:
                    actual_tile = image[tile["start"] : tile["stop"]]
                    if image.dtype.kind == "f":
                        np.testing.assert_allclose(
                            actual_tile,
                            data["image"],
                            rtol=1e-6,
                            atol=1e-7,
                            err_msg=filename,
                        )
                    else:
                        np.testing.assert_array_equal(actual_tile, data["image"])
        elif path.suffix == ".png":
            with Image.open(path) as image:
                image.verify()
    shifts = json.loads((generated / "data/register_global.json").read_text())
    expected_shifts = json.loads((reference / "register_global.json").read_text())
    assert shifts.keys() == expected_shifts.keys()
    for roi, cycles in expected_shifts.items():
        assert shifts[roi].keys() == cycles.keys()
        for cycle, _shift in cycles.items():
            np.testing.assert_allclose(shifts[roi][cycle], _shift, rtol=1e-6, atol=1e-7)
    # The current raw-stack projection stays within 0.1 px of the older reference.
    legacy = json.loads(
        Path(
            "pyhim-small-dataset/register_global/OUT/global/alignImages/data/shifts.json"
        ).read_text()
    )
    for cycle, _shift in legacy["ROI:005"].items():
        np.testing.assert_allclose(
            shifts["ROI:005"][cycle][1:], _shift, atol=0.1, rtol=0
        )
    actual = Table.read(generated / "data/register_global.ecsv")
    expected = Table.read(reference / "register_global.ecsv")
    for table in (actual, expected):
        table.sort("aligned file")
    assert actual.colnames == expected.colnames
    assert len(actual) == len(expected)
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


def test_align_by_block(tmp_path):
    dataset = Path("pyhim-small-dataset/register_global")
    inputs = tmp_path / "block"
    shutil.copytree(dataset / "IN/block", inputs)
    main(["-F", str(inputs), "-C", "register_global"])

    data = inputs / "register_global/data"
    reference = dataset / "OUT/block/alignImages/data"
    expected_shifts = json.loads((reference / "shifts.json").read_text())["ROI:005"]
    shifts = json.loads((data / "register_global.json").read_text())
    assert shifts.keys() == {"ROI:005"}
    roi_shifts = shifts["ROI:005"]
    assert roi_shifts.keys() == {"DAPI", "RT26", "RT27"}
    np.testing.assert_array_equal(roi_shifts["RT27"], [0, 0, 0])
    for cycle, expected in expected_shifts.items():
        # The historical fixture stores only the two in-plane shifts.
        np.testing.assert_allclose(
            roi_shifts[cycle], [0, *expected], atol=0.5, rtol=0, err_msg=cycle
        )

    fiducials = {"DAPI": "ch01", "RT26": "ch00", "RT27": "ch00"}
    table = Table.read(data / "register_global.ecsv")
    assert len(table) == len(fiducials)
    assert set(table["reference file"]) == {
        "scan_001_RT27_005_ROI_converted_decon_ch00.tif"
    }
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
                block_map = np.load(data / f"{image.stem}_{metric}.npy")
                assert block_map.shape == (2, 2)
                assert np.isfinite(block_map).all()
        else:
            np.testing.assert_allclose(
                registered, shift(projected, roi_shifts[cycle][1:])
            )
