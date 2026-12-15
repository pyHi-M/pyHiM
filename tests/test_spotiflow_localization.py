"""Check point identity, metric sampling and localization export."""

import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.table import Table

from imageProcessing.segmentation3D import PointDetections3D, Segmentation3D
from imageProcessing.segmentSources3D import measure_point_detections


def test_point_measurements_preserve_indices():
    z, y, x = np.indices((15, 15, 15))
    image = np.exp(-((z - 7) ** 2 + (y - 7) ** 2 + (x - 7) ** 2) / 3.0)
    points = np.array([[0.0, 0.0, 0.0], [7.2, 7.1, 7.3]])
    p = {"spotiflow": {"window_radius": [3, 3, 3]}}
    metrics, kept = measure_point_detections(points, image, p)
    np.testing.assert_array_equal(kept, [1])
    np.testing.assert_array_equal(metrics[0], points[1:])
    assert np.isfinite(metrics[1][0])


def test_point_adapter(monkeypatch, caplog):
    caplog.set_level("INFO")
    sf = pytest.importorskip("spotiflow.model")

    class Model:
        config = SimpleNamespace(
            is_3d=True, in_channels=1, out_channels=1, compute_flow=True
        )

        def predict(self, image, **kwargs):
            assert kwargs["subpix"] is True
            assert "coordinate_mode" not in kwargs
            return np.array([[3.2, 4.1, 5.3]]), SimpleNamespace(prob=np.array([0.85]))

    monkeypatch.setattr(sf.Spotiflow, "from_pretrained", lambda *a, **kw: Model())
    result = Segmentation3D().segment_sources(
        np.ones((8, 8, 8)), {"3Dmethod": "spotiflow"}
    )
    np.testing.assert_allclose(result.points, [[3.2, 4.1, 5.3]])
    np.testing.assert_allclose(result.probabilities, [0.85])
    assert "Spotiflow segmentation: model=smfish_3d" in caplog.text
    assert "resolved device=cpu" in caplog.text
    assert "Spotiflow segmentation returned 1 detections" in caplog.text
    native = Segmentation3D().segment_sources(
        np.ones((8, 8, 8)),
        {"3Dmethod": "spotiflow", "spotiflow": {"coordinate_mode": "native"}},
    )
    np.testing.assert_array_equal(native.points, result.points)
    Model.config.compute_flow = False
    with pytest.raises(ValueError, match="subpixel flow"):
        Segmentation3D().segment_sources(
            np.ones((8, 8, 8)),
            {"3Dmethod": "spotiflow", "spotiflow": {"coordinate_mode": "native"}},
        )


def _run_point_export(tmp_path, monkeypatch, coordinate_mode):
    from pyHiM import main

    inputs = tmp_path / "inputs"
    shutil.copytree("pyhim-small-dataset/localize_3d/IN/full_stack_stardist", inputs)
    config_path = next(inputs.glob("*.json"))
    config = json.loads(config_path.read_text())
    for scope in [config.get("common", {})] + list(config.get("labels", {}).values()):
        if "segmentedObjects" in scope:
            scope["segmentedObjects"].update(
                {"3Dmethod": "spotiflow", "reducePlanes": False}
            )
            scope["segmentedObjects"].setdefault("spotiflow", {})[
                "coordinate_mode"
            ] = coordinate_mode
    config_path.write_text(json.dumps(config))
    seeds = []

    def detect(self, image, p, parallel_execution=False):
        center = np.array(image.shape) // 2
        seeds.append(center.astype(float) + 0.2)
        return PointDetections3D(
            np.array([[0.0, 0.0, 0.0], center + 0.2]), np.array([0.6, 0.9])
        )

    monkeypatch.setattr(Segmentation3D, "segment_sources", detect)
    fit_calls = []

    def fit(image, spots, *a, **kw):
        if coordinate_mode == "native":
            pytest.fail("Gaussian fitter was called in native mode")
        fit_calls.append(spots.copy())
        return spots + 0.1

    monkeypatch.setattr("imageProcessing.segmentSources3D.fit_subpixel", fit)
    main(["-F", str(inputs), "-C", "localize_3d"])
    primary = Table.read(
        inputs / "localize_3d/data/segmentedObjects_3D_barcode.ecsv",
        format="ascii.ecsv",
    )
    audits = list(inputs.glob("localize_3d/data/*_spotiflow_native.ecsv"))
    assert len(primary) == len(seeds) == len(audits)
    assert len(fit_calls) == (0 if coordinate_mode == "native" else len(seeds))
    assert primary.meta["coordinate_mode"] == coordinate_mode
    run_log = max(
        inputs.glob("logs/*.log"), key=lambda path: path.stat().st_mtime_ns
    ).read_text()
    assert "backend=spotiflow: segmentation started" in run_log
    assert "backend=spotiflow: segmentation completed in" in run_log
    assert "cycle processing completed in" in run_log
    import re

    summaries = [line for line in run_log.splitlines() if ": TIMING " in line]
    assert len(summaries) == len(seeds)
    for line in summaries:
        timings = {
            name: float(value) for name, value in re.findall(r"(\w+)=([0-9.]+)s", line)
        }
        for stage in (
            "image_loading",
            "z_resampling",
            "plane_selection_and_background",
            "registration",
            "preprocessing",
            "segmentation",
            "quality_measurements",
            "gaussian_fitting",
            "table_construction",
            "plotting_and_image_output",
            "native_audit_output",
            "postprocessing",
            "total",
        ):
            assert timings[stage] >= 0
        if coordinate_mode == "native":
            assert timings["gaussian_fitting"] == 0
        assert timings["total"] == pytest.approx(
            sum(
                timings[stage]
                for stage in ("preprocessing", "segmentation", "postprocessing")
            ),
            abs=0.002,
        )
    assert "folder table aggregation/export completed in" in run_log

    np.testing.assert_allclose(primary["spotiflow_probability"], 0.9)
    for path in audits:
        audit = Table.read(path, format="ascii.ecsv")
        assert list(audit["status"]) == ["measurement_rejected", "exported"]
        native = audit[1]
        final = primary[primary["Buid"] == native["Buid"]][0]
        for axis in ("zcentroid", "xcentroid", "ycentroid"):
            assert final[axis] == pytest.approx(
                native[axis] + (0 if coordinate_mode == "native" else 0.1), abs=1e-4
            )
    return primary


def test_point_export_and_native_coordinates(tmp_path, monkeypatch):
    gaussian = _run_point_export(tmp_path / "gaussian", monkeypatch, "gaussian")
    native = _run_point_export(tmp_path / "native", monkeypatch, "native")
    assert gaussian.colnames == native.colnames
    for column in gaussian.colnames:
        if column not in ("Buid", "zcentroid", "xcentroid", "ycentroid"):
            np.testing.assert_allclose(
                gaussian[column], native[column], equal_nan=True, err_msg=column
            )


def test_coordinate_mode_validation():
    from imageProcessing.segmentation3D import spotiflow_coordinate_mode

    assert spotiflow_coordinate_mode({}) == "gaussian"
    assert spotiflow_coordinate_mode({"coordinate_mode": "native"}) == "native"
    with pytest.raises(ValueError, match="coordinate_mode"):
        spotiflow_coordinate_mode({"coordinate_mode": "invalid"})
    with pytest.raises(ValueError, match="subpix"):
        spotiflow_coordinate_mode({"coordinate_mode": "native", "subpix": False})


def test_legacy_traceratops_factory(monkeypatch):
    from imageProcessing.segmentSources3D import new_localization_table

    legacy = Table({"snr": [5.0]})
    monkeypatch.setattr(
        "imageProcessing.segmentSources3D.create_output_table", lambda: legacy.copy()
    )
    table = new_localization_table()
    assert np.isnan(table["spotiflow_probability"][0])
    assert table["snr"][0] == 5
