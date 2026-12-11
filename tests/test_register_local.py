"""Regression tests for local 3D registration."""

import shutil
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table
from PIL import Image

from pyHiM import main


INPUTS = Path("pyhim-small-dataset/register_local/IN")
REFERENCE = Path(__file__).with_name("fixtures") / "register_local"
OUTPUT_TABLE = Path("alignImages/data/register_global_block3D.ecsv")


def test_with_global_done(tmp_path):
    inputs = tmp_path / "with_global"
    shutil.copytree(INPUTS / "with_global", inputs)
    main(["-F", str(inputs), "-C", "register_local"])

    actual = Table.read(inputs / OUTPUT_TABLE)
    expected = Table.read(REFERENCE / "with_global_block3D.ecsv")
    assert actual.colnames == expected.colnames
    assert len(actual) == len(expected)
    for table in (actual, expected):
        table.sort(["aligned file", "block_i", "block_j"])
    for column in expected.colnames:
        if expected[column].dtype.kind == "f":
            np.testing.assert_allclose(
                actual[column],
                expected[column],
                rtol=1e-6,
                atol=1e-7,
                equal_nan=False,
                err_msg=column,
            )
        else:
            np.testing.assert_array_equal(
                actual[column], expected[column], err_msg=column
            )

    for filename in set(expected["aligned file"]):
        for suffix in ("bkgSubstracted", "shiftMatrices", "3Dalignments", "MSEblocks"):
            path = inputs / "alignImages" / f"{filename}_{suffix}.png"
            with Image.open(path) as plot:
                assert plot.format == "PNG"
                plot.verify()


def test_without_register_global(tmp_path):
    inputs = tmp_path / "alone"
    shutil.copytree(INPUTS / "alone", inputs)
    with pytest.raises(
        SystemExit, match=r"Could not find shift value\s+for this ROI: 005"
    ):
        main(["-F", str(inputs), "-C", "register_local"])
    assert not (inputs / OUTPUT_TABLE).exists()
