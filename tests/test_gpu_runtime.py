"""Early GPU library initialization without requiring NVIDIA hardware."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from core import gpu_runtime


def run_args(tmp_path, device="cuda", commands=None, overrides=None):
    settings = {"mask_3d_method": "cellpose", "cellpose": {"device": device}}
    raw = {"common": {"segmentedObjects": settings}, "labels": overrides or {}}
    (tmp_path / "parameters.json").write_text(json.dumps(raw))
    return SimpleNamespace(
        cmd_list=commands or ["mask_3d"], data_path=str(tmp_path), params_path=None
    )


def test_effective_requests_and_cpu_paths(tmp_path):
    args = run_args(
        tmp_path,
        overrides={
            "DAPI": {"segmentedObjects": {"cellpose": {"device": "cpu"}}},
            "mask": {"segmentedObjects": {"mask_3d_method": "stardist"}},
        },
    )
    assert gpu_runtime.requested_torch_devices(args) == []
    args = run_args(tmp_path, commands=["project"])
    assert gpu_runtime.requested_torch_devices(args) == []
    args = run_args(tmp_path, device="cpu")
    assert gpu_runtime.requested_torch_devices(args) == []
    args = run_args(tmp_path, device="auto")
    assert set(gpu_runtime.requested_torch_devices(args)) == {"auto"}


def test_spotiflow_and_explicit_parameters_file(tmp_path):
    config = tmp_path / "custom.json"
    config.write_text(
        json.dumps(
            {
                "common": {
                    "segmentedObjects": {
                        "3Dmethod": "spotiflow",
                        "spotiflow": {"device": "cuda"},
                    }
                }
            }
        )
    )
    args = SimpleNamespace(
        cmd_list=["localize_3d"], data_path=str(tmp_path), params_path=str(config)
    )
    assert set(gpu_runtime.requested_torch_devices(args)) == {"cuda"}


def test_cli_restarts_with_private_libraries(tmp_path, monkeypatch):
    args = run_args(tmp_path)
    lib = tmp_path / "torch-lib"
    lib.mkdir()
    (lib / "libcudnn.so.8").touch()
    monkeypatch.setattr(gpu_runtime, "torch_library_directory", lambda: lib)
    monkeypatch.setattr(gpu_runtime, "_PREPARED", False)
    monkeypatch.delenv("PYHIM_CUDA_LIBRARY_PATH", raising=False)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/old/cuda")
    monkeypatch.setenv("LD_PRELOAD", "/old/libcudnn.so")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-test-uuid")
    monkeypatch.setattr(sys, "argv", ["pyhim", "-F", str(tmp_path), "-C", "mask_3d"])
    calls = []

    class Restart(BaseException):
        pass

    def restart(executable, argv, env):
        calls.append((executable, argv, env))
        raise Restart()

    monkeypatch.setattr(os, "execve", restart)
    with pytest.raises(Restart):
        gpu_runtime.prepare_gpu_runtime(args, allow_reexec=True)
    executable, argv, env = calls[0]
    assert executable == sys.executable
    entry_script = str(Path(gpu_runtime.__file__).resolve().parents[1] / "pyHiM.py")
    assert argv == [sys.executable, entry_script, *sys.argv[1:]]
    assert env["LD_LIBRARY_PATH"] == str(lib)
    assert env["PYHIM_CUDA_LIBRARY_PATH"] == str(lib)
    assert "LD_PRELOAD" not in env
    assert env["CUDA_VISIBLE_DEVICES"] == "GPU-test-uuid"
    assert os.environ["LD_LIBRARY_PATH"] == "/old/cuda"


def test_warmup_happens_once_before_tensorflow(tmp_path, monkeypatch):
    args = run_args(tmp_path)
    monkeypatch.setattr(gpu_runtime, "_PREPARED", False)
    monkeypatch.setattr(gpu_runtime, "torch_library_directory", lambda: tmp_path)
    monkeypatch.delitem(sys.modules, "tensorflow", raising=False)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)),
    )
    calls = []
    monkeypatch.setattr(
        gpu_runtime, "initialize_torch_cuda", lambda: calls.append("warm")
    )
    gpu_runtime.prepare_gpu_runtime(args)
    monkeypatch.setitem(sys.modules, "tensorflow", SimpleNamespace())
    gpu_runtime.prepare_gpu_runtime(args)
    assert calls == ["warm"]


def test_auto_fallback_and_explicit_cuda_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_runtime, "_PREPARED", False)
    monkeypatch.setattr(gpu_runtime, "torch_library_directory", lambda: tmp_path)
    monkeypatch.delitem(sys.modules, "tensorflow", raising=False)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )
    gpu_runtime.prepare_gpu_runtime(run_args(tmp_path, device="auto"))
    with pytest.raises(RuntimeError, match="CUDA requested"):
        gpu_runtime.prepare_gpu_runtime(run_args(tmp_path))


def test_api_does_not_restart_initialized_tensorflow(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_runtime, "_PREPARED", False)
    monkeypatch.setattr(gpu_runtime, "torch_library_directory", lambda: tmp_path)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)),
    )
    monkeypatch.setitem(sys.modules, "tensorflow", SimpleNamespace())
    with pytest.raises(RuntimeError, match="fresh process"):
        gpu_runtime.prepare_gpu_runtime(run_args(tmp_path))


def test_importing_cli_does_not_import_frameworks():
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import pyHiM,sys; assert 'tensorflow' not in sys.modules; assert 'torch' not in sys.modules",
        ],
        env=env,
        check=True,
    )


def test_auto_cpu_api_allows_preimported_tensorflow(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_runtime, "_PREPARED", False)
    monkeypatch.setattr(gpu_runtime, "torch_library_directory", lambda: tmp_path)
    monkeypatch.setitem(sys.modules, "tensorflow", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )
    gpu_runtime.prepare_gpu_runtime(run_args(tmp_path, device="auto"))


def test_legacy_config_discovery_matches_data_manager(tmp_path, monkeypatch):
    args = run_args(tmp_path, device="cpu")
    legacy = {
        "common": {
            "segmentedObjects": {
                "mask_3d_method": "cellpose",
                "cellpose": {"device": "cuda"},
            }
        }
    }
    (tmp_path / "infoList.json").write_text(json.dumps(legacy))
    monkeypatch.setattr(
        os,
        "walk",
        lambda root: [(str(tmp_path), [], ["infoList.json", "parameters.json"])],
    )
    assert set(gpu_runtime.requested_torch_devices(args)) == {"cuda"}


def test_cli_restarts_with_separate_nvidia_libraries(tmp_path, monkeypatch):
    args = run_args(tmp_path)
    lib = tmp_path / "site-packages" / "torch" / "lib"
    lib.mkdir(parents=True)
    cudnn = lib.parent.parent / "nvidia" / "cudnn" / "lib"
    nvrtc = lib.parent.parent / "nvidia" / "cuda_nvrtc" / "lib"
    cudnn.mkdir(parents=True)
    nvrtc.mkdir(parents=True)
    (cudnn / "libcudnn.so.9").touch()
    monkeypatch.setattr(gpu_runtime, "torch_library_directory", lambda: lib)
    monkeypatch.setattr(gpu_runtime, "_PREPARED", False)
    monkeypatch.delenv("PYHIM_CUDA_LIBRARY_PATH", raising=False)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/old/cuda")
    monkeypatch.setenv("LD_PRELOAD", "/old/libcudnn.so")

    class Restart(BaseException):
        pass

    def restart(executable, argv, env):
        expected = os.pathsep.join(map(str, [lib, nvrtc, cudnn]))
        assert env["LD_LIBRARY_PATH"] == expected
        assert env["PYHIM_CUDA_LIBRARY_PATH"] == expected
        assert "LD_PRELOAD" not in env
        raise Restart()

    monkeypatch.setattr(os, "execve", restart)
    with pytest.raises(Restart):
        gpu_runtime.prepare_gpu_runtime(args, allow_reexec=True)
