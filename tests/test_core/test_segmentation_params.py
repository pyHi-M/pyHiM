"""Compatibility checks for segmentation parameter files."""

import pytest

from core.parameters import Params


@pytest.mark.parametrize(
    "settings, expected",
    [
        ({"tesselation": False}, False),
        ({"tesselation": True}, True),
        ({"tessellation": False}, False),
        ({"tessellation": True, "tesselation": False}, True),
        ({"tessellation": False, "tesselation": True}, False),
        ({}, True),
    ],
)
def test_tessellation_parameter_compatibility(settings, expected):
    original = settings.copy()
    params = Params({"segmentedObjects": settings}, ["segmentation"])

    assert params.segmentation.tessellation is expected
    assert "tesselation" not in params.segmentation.unknown_params
    assert settings == original
