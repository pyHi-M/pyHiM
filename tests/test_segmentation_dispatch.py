"""Check algorithm dispatch and the pipeline return contracts."""

import numpy as np
import pytest

from core.parameters import SegmentationParams
from imageProcessing.segmentation3D import Segmentation3D


def test_stardist_source_contract(monkeypatch):
    labels = np.array([[[0, 2], [1, 0]]])
    monkeypatch.setattr(
        "imageProcessing.segmentation3D._segment_3d_volumes_stardist",
        lambda *args, **kwargs: labels,
    )
    foreground, result = Segmentation3D().segment_sources(
        labels,
        {"3Dmethod": "stardist", "stardist_basename": "", "stardist_network": ""},
    )
    assert foreground is labels
    assert result is labels


def test_mask_default_and_contract(monkeypatch):
    params = SegmentationParams.from_dict({})
    assert params.mask_3d_method == "stardist"
    expected = (np.ones((2, 2, 2)), np.full((2, 2, 2), 3))
    monkeypatch.setattr(
        "imageProcessing.segmentation3D._segment_3d_masks",
        lambda *args, **kwargs: expected,
    )
    result = Segmentation3D().segment_masks(expected[0], params, "DAPI")
    assert result[0] is expected[0]
    assert result[1] is expected[1]


def test_unknown_algorithms():
    segmenter = Segmentation3D()
    params = SegmentationParams.from_dict({"mask_3d_method": "invalid"})
    with pytest.raises(ValueError, match="mask_3d_method"):
        segmenter.segment_masks(None, params, "DAPI")
    with pytest.raises(ValueError, match="3Dmethod"):
        segmenter.segment_sources(None, {"3Dmethod": "invalid"})


@pytest.mark.parametrize("gpu_enabled", [False, True])
def test_stardist_reports_tensorflow_device(monkeypatch, caplog, gpu_enabled):
    from types import SimpleNamespace

    import tensorflow as tf

    from imageProcessing.segmentation3D import log_stardist_device

    caplog.set_level("INFO")
    devices = [SimpleNamespace(name="/physical_device:GPU:0")] if gpu_enabled else []
    monkeypatch.setattr(tf.config, "get_visible_devices", lambda kind: devices)
    log_stardist_device()
    if gpu_enabled:
        assert "StarDist inference: TensorFlow GPU enabled" in caplog.text
    else:
        assert "StarDist inference device: CPU" in caplog.text
