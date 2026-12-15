"""Prepare PyTorch CUDA libraries before importing TensorFlow-dependent modules.

Only standard-library imports are permitted at module scope. Linux's dynamic
loader reads library search paths at process startup, so a CLI restart is needed
when external CUDA paths could take precedence over the wheel's libraries.
"""

import copy
import importlib.util
import json
import os
import sys
from pathlib import Path

_PREPARED = False
_MARKER = "PYHIM_CUDA_LIBRARY_PATH"


def _merge(base, override):
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def requested_torch_devices(run_args):
    """Read effective backend/device choices without importing the ML stack."""
    commands = {command.lower() for command in run_args.cmd_list}
    if not commands.intersection({"mask_3d", "localize_3d"}):
        return []
    if run_args.params_path:
        path = Path(run_args.params_path)
    else:
        # Match DataManager.extract_files/find_param_file discovery order,
        # including legacy infoList.json when both filenames are present.
        path = None
        for directory, _, filenames in os.walk(run_args.data_path):
            path = next(
                (
                    Path(directory) / name
                    for name in filenames
                    if name in ("parameters.json", "infoList.json")
                ),
                None,
            )
            if path is not None:
                break
    if path is None or not path.is_file():
        return []  # Let DataManager report missing configuration normally.
    raw = json.loads(path.read_text())
    common = raw.get("common", {}).get("segmentedObjects", {})
    requests = []
    for label in ("DAPI", "mask", "barcode", "fiducial"):
        settings = _merge(
            common, raw.get("labels", {}).get(label, {}).get("segmentedObjects", {})
        )
        backend = None
        if "mask_3d" in commands and label in ("DAPI", "mask"):
            if settings.get("mask_3d_method", "stardist") == "cellpose":
                backend = "cellpose"
        if "localize_3d" in commands and label in ("barcode", "fiducial"):
            method = settings.get("_3Dmethod", "None")
            if method == "None":
                method = settings.get("3Dmethod", "stardist")
            if method == "spotiflow":
                backend = "spotiflow"
        if backend:
            device = settings.get(backend, {}).get("device", "cpu")
            if device in ("auto", "cuda"):
                requests.append(device)
    return requests


def torch_library_directory():
    spec = importlib.util.find_spec("torch")
    if spec is None or spec.origin is None:
        raise ImportError(
            "Install the pyHiM segmentation environment to use a PyTorch GPU backend"
        )
    return Path(spec.origin).parent / "lib"


def initialize_torch_cuda():
    """Load cuDNN's convolution components before another framework can load them."""
    import torch

    # fork_rng preserves application RNG state while initializing a small model.
    with torch.random.fork_rng(devices=[0]):
        layer = torch.nn.Conv2d(2, 32, 3, padding=1).cuda().eval()
        x = torch.ones((1, 2, 224, 224), device="cuda")
        with torch.inference_mode():
            y = layer(x)
            torch.cuda.synchronize()
        del y, x, layer
    torch.cuda.empty_cache()
    print(
        f"PyHiM CUDA runtime ready: {torch.cuda.get_device_name(0)}, cuDNN {torch.backends.cudnn.version()}",
        flush=True,
    )


def prepare_gpu_runtime(run_args, allow_reexec=False):
    """Bootstrap only selected PyTorch GPU workflows, before heavy imports."""
    global _PREPARED
    devices = requested_torch_devices(run_args)
    if not devices or _PREPARED:
        return
    library_dir = torch_library_directory().resolve()
    # Modern wheels install CUDA components as separate nvidia-* packages;
    # older cu118 wheels bundle them directly under torch/lib.
    library_dirs = [library_dir]
    nvidia_root = library_dir.parent.parent / "nvidia"
    if nvidia_root.is_dir():
        library_dirs.extend(
            sorted(
                path.resolve() for path in nvidia_root.glob("*/lib") if path.is_dir()
            )
        )
    bundled_cudnn = sys.platform.startswith("linux") and any(
        any(path.glob("libcudnn*.so*")) for path in library_dirs
    )
    library_path = os.pathsep.join(map(str, library_dirs))
    # Checking both path and marker avoids loops while still fixing changed paths.
    needs_restart = bundled_cudnn and (
        os.environ.get(_MARKER) != library_path
        or os.environ.get("LD_LIBRARY_PATH") != library_path
        or bool(os.environ.get("LD_PRELOAD"))
    )
    if needs_restart and allow_reexec:
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = library_path
        env.pop("LD_PRELOAD", None)
        env[_MARKER] = library_path
        print(
            "Preparing bundled PyTorch CUDA libraries; restarting pyHiM once",
            flush=True,
        )
        entry_script = str(Path(__file__).resolve().parents[1] / "pyHiM.py")
        os.execve(sys.executable, [sys.executable, entry_script, *sys.argv[1:]], env)
        raise RuntimeError("pyHiM CUDA startup restart returned unexpectedly")
    import torch

    if not torch.cuda.is_available():
        if "cuda" in devices:
            raise RuntimeError(
                "CUDA requested but unavailable; check the environment, driver and CUDA_VISIBLE_DEVICES"
            )
        return  # auto uses CPU; TensorFlow retains its usual startup behavior.
    if "tensorflow" in sys.modules:
        raise RuntimeError(
            "PyTorch GPU startup must precede TensorFlow imports. Use the normal pyhim CLI in a fresh process."
        )
    try:
        initialize_torch_cuda()
    except Exception as exc:
        raise RuntimeError(
            "PyHiM CUDA convolution initialization failed before TensorFlow import. Check GPU architecture and CUDA/cuDNN libraries; use a fresh pyhim CLI process or select device=cpu."
        ) from exc
    _PREPARED = True
