"""Synthetic checks for distance-transform watershed markers."""

import multiprocessing
from unittest.mock import Mock

import numpy as np
import pytest
from scipy import ndimage as ndi
from skimage.segmentation import watershed

from imageProcessing import segmentMasks
from imageProcessing.segmentMasks import _distance_peak_centers


def test_flat_distance_maximum_has_one_central_marker():
    mask = np.zeros((25, 25, 45), dtype=bool)
    mask[9:16, 9:16, 9:36] = True
    distance = ndi.distance_transform_edt(mask)
    # The long flat ridge used to acquire several spaced seeds for one maximum.
    centers = _distance_peak_centers(distance, np.ones((5, 5, 5)), 6, mask)
    np.testing.assert_array_equal(centers, [[12, 12, 22]])
    markers = np.zeros(mask.shape, dtype=int)
    markers[tuple(centers.T)] = 1
    result = watershed(-distance, markers, mask=mask)
    np.testing.assert_array_equal(result > 0, mask)


def test_touching_spots_with_distinct_maxima_remain_separate():
    grid = np.indices((31, 31, 41))
    mask = np.zeros(grid.shape[1:], dtype=bool)
    for center in [(15, 15, 15), (15, 15, 23)]:
        mask |= sum((axis - c) ** 2 for axis, c in zip(grid, center)) <= 25
    assert ndi.label(mask)[1] == 1
    distance = ndi.distance_transform_edt(mask)
    centers = _distance_peak_centers(distance, np.ones((5, 5, 5)), 6, mask)
    np.testing.assert_array_equal(centers, [[15, 15, 15], [15, 15, 23]])
    markers = np.zeros(mask.shape, dtype=int)
    markers[tuple(centers.T)] = np.arange(1, len(centers) + 1)
    result = watershed(-distance, markers, mask=mask)
    assert set(np.unique(result)) == {0, 1, 2}
    np.testing.assert_array_equal(result > 0, mask)


def test_empty_mask_has_no_markers():
    mask = np.zeros((9, 9, 9), dtype=bool)
    centers = _distance_peak_centers(mask.astype(float), np.ones((3, 3, 3)), 2, mask)
    assert centers.shape == (0, 3)


@pytest.mark.parametrize(
    "deblend",
    [
        segmentMasks._deblend_3d_segmentation,
        segmentMasks._deblend_3d_segmentation_advanced,
    ],
)
def test_deblending_uses_full_volume_distances(deblend, monkeypatch):
    z, y, x = np.ogrid[:40, :64, :64]
    # This sphere crosses the old chunk boundaries away from its center.
    mask = (z - 15) ** 2 + (y - 17) ** 2 + (x - 17) ** 2 <= 5**2
    monkeypatch.setattr(multiprocessing, "cpu_count", lambda: 64)
    find_peaks = Mock(wraps=segmentMasks.peak_local_max)
    monkeypatch.setattr(segmentMasks, "peak_local_max", find_peaks)

    deblend(mask)

    (distance,), _ = find_peaks.call_args_list[0]
    np.testing.assert_array_equal(distance, ndi.distance_transform_edt(mask))
