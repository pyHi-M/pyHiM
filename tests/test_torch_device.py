"""Device selection without requiring GPU hardware."""

import pytest

from imageProcessing.segmentation3D import resolve_torch_device


def test_torch_device_selection(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_torch_device("cpu") == "cpu"
    assert resolve_torch_device("auto") == "cpu"
    with pytest.raises(RuntimeError, match="CUDA requested"):
        resolve_torch_device("cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_torch_device("auto") == "cuda"
    assert resolve_torch_device("cuda") == "cuda"
    with pytest.raises(ValueError):
        resolve_torch_device("invalid")


def test_tensorflow_can_be_kept_on_cpu(monkeypatch):
    import sys
    from types import SimpleNamespace

    from pyHiM import _log_available_gpus

    calls = []
    config = SimpleNamespace(
        set_visible_devices=lambda devices, kind: calls.append((devices, kind)),
        list_physical_devices=lambda kind: [],
    )
    monkeypatch.setitem(sys.modules, "tensorflow", SimpleNamespace(config=config))
    monkeypatch.setenv("PYHIM_TENSORFLOW_CPU", "1")
    _log_available_gpus()
    assert calls == [([], "GPU")]


def test_tensorflow_cpu_request_does_not_silently_fail(monkeypatch):
    import sys
    from types import SimpleNamespace

    from pyHiM import _log_available_gpus

    def initialized(*args):
        raise RuntimeError("already initialized")

    monkeypatch.setitem(
        sys.modules,
        "tensorflow",
        SimpleNamespace(config=SimpleNamespace(set_visible_devices=initialized)),
    )
    monkeypatch.setenv("PYHIM_TENSORFLOW_CPU", "1")
    with pytest.raises(RuntimeError, match="fresh process"):
        _log_available_gpus()
