"""Cellpose adapter contracts without model downloads."""

from types import SimpleNamespace

import numpy as np
import pytest

from core.parameters import SegmentationParams
from imageProcessing.segmentation3D import Segmentation3D


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("empty", [False, True])
def test_cellpose_contract_and_geometry(monkeypatch, empty, device):
    models = pytest.importorskip("cellpose.models")
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: device == "cuda")
    labels = np.zeros((4, 8, 8), dtype=np.uint16)
    labels[:, 2:4, 2:4] = 3
    labels[:, 4:6, 2:4] = 7  # touching but distinct
    if empty:
        labels[:] = 0
    calls = []

    class Model:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def eval(self, image, **kwargs):
            assert kwargs["anisotropy"] == 5
            assert kwargs["do_3D"] and kwargs["z_axis"] == 0
            return labels, None, None

    monkeypatch.setattr(models, "CellposeModel", Model)
    params = SegmentationParams.from_dict({"mask_3d_method": "cellpose"})
    params.cellpose["device"] = device
    acq = SimpleNamespace(pixelSizeZ=0.25, pixelSizeXY=0.1, zBinning=2)
    segmenter = Segmentation3D()
    for _ in range(2):
        foreground, result = segmenter.segment_masks(labels, params, "DAPI", acq)
        np.testing.assert_array_equal(result, labels)
        np.testing.assert_array_equal(foreground, labels > 0)
        assert result.dtype == np.int32
    assert len(calls) == 1
    assert calls[0]["gpu"] == (device == "cuda")
    assert calls[0]["model_type"] == "nuclei"


def test_cellpose_invalid_settings():
    params = SegmentationParams.from_dict(
        {"mask_3d_method": "cellpose", "cellpose": {"diameter": -1}}
    )
    acq = SimpleNamespace(pixelSizeZ=0.25, pixelSizeXY=0.1, zBinning=2)
    with pytest.raises(ValueError, match="diameter"):
        Segmentation3D().segment_masks(np.zeros((4, 8, 8)), params, "DAPI", acq)


def test_cellpose_saved_instance_labels(tmp_path, monkeypatch):
    import json
    import shutil
    from pathlib import Path

    from pyHiM import main

    models = pytest.importorskip("cellpose.models")

    class Model:
        def __init__(self, **kwargs):
            pass

        def eval(self, image, **kwargs):
            labels = np.zeros(image.shape, dtype=np.uint16)
            labels[1:4, 10:15, 10:15] = 3
            labels[1:4, 15:20, 10:15] = 7
            return labels, None, None

    monkeypatch.setattr(models, "CellposeModel", Model)
    dataset = Path("pyhim-small-dataset/resources/small_dataset")
    inputs = tmp_path / "inputs"
    shutil.copytree(dataset / "IN", inputs)
    shifts = inputs / "alignImages/data"
    shifts.mkdir(parents=True)
    shutil.copyfile(
        dataset / "OUT/alignImages/data/shifts.json", shifts / "alignImages.json"
    )
    config_path = inputs / "parameters.json"
    config = json.loads(config_path.read_text())
    config["common"]["segmentedObjects"]["mask_3d_method"] = "cellpose"
    config_path.write_text(json.dumps(config))
    main(["-F", str(inputs), "-C", "mask_3d"])
    outputs = list(inputs.glob("*/data/*DAPI*_3Dmasks.npy"))
    assert len(outputs) == 1
    saved = np.load(outputs[0])
    assert saved.dtype == np.int32
    assert set(np.unique(saved)) == {0, 1, 2}
    assert saved[2, 12, 12] != saved[2, 17, 12]
    projections = list(inputs.glob("*/data/*DAPI*_Masks.npy"))
    assert len(projections) == 1
    np.testing.assert_array_equal(np.load(projections[0]), saved.max(axis=0))


@pytest.mark.parametrize(
    "options,exception",
    [
        ({"pretrained_model": "/does/not/exist"}, FileNotFoundError),
        ({"model_type": "invalid-model"}, ValueError),
        ({"unexpected": True}, ValueError),
        ({"device": "invalid"}, ValueError),
    ],
)
def test_cellpose_rejects_invalid_configuration(options, exception):
    pytest.importorskip("cellpose")
    params = SegmentationParams.from_dict(
        {"mask_3d_method": "cellpose", "cellpose": options}
    )
    acq = SimpleNamespace(pixelSizeZ=0.25, pixelSizeXY=0.1, zBinning=2)
    with pytest.raises(exception):
        Segmentation3D().segment_masks(np.zeros((4, 8, 8)), params, "DAPI", acq)
