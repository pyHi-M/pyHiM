# CPU and NVIDIA GPU environments

The same `cellpose/spotiflow/environments` branch supports CPU and experimental
NVIDIA execution for Cellpose 3 and Spotiflow. Both package installation and
backend device selection matter. The CUDA locks are dependency-checked and tested on CPU, but GPU
execution has not been verified on NVIDIA hardware in the development workspace.

## Install alongside an existing pyHiM installation

Use a new checkout and new environment paths. With uv installed:

```bash
mkdir -p "$HOME/Repositories"
cd "$HOME/Repositories"
git clone --branch cellpose/spotiflow/environments --recurse-submodules \
  https://github.com/pyHi-M/pyHiM.git pyHiM-segmentation
cd pyHiM-segmentation

# Choose CPU or a CUDA stack, using separate paths.
bash install_pyhim_cellpose3_spotiflow_uv.sh "$HOME/.venvs/pyhim311-seg-cpu" cpu
UV_HTTP_TIMEOUT=300 bash install_pyhim_cellpose3_spotiflow_uv.sh "$HOME/.venvs/pyhim311-seg-cu128" cu128
# Legacy alternative for RTX 2080 Ti; does not support Blackwell:
bash install_pyhim_cellpose3_spotiflow_uv.sh "$HOME/.venvs/pyhim311-seg-cu118" cu118
```

The installer refuses existing environment paths. CPU remains its default when
its second argument is omitted. Each environment installs the same checkout in
editable mode: code edits affect both, while installed libraries remain separate.
Your original installation should use its original checkout and environment.

| Environment | PyTorch / torchvision | TensorFlow | Intended GPUs |
|---|---|---|---|
| `cpu` | 2.1.2 / 0.16.2 (CPU) | 2.12.1 | CPU |
| `cu118` | 2.1.2+cu118 / 0.16.2+cu118 | 2.12.1 | RTX 2080 Ti; excludes Blackwell |
| `cu128` | 2.7.1+cu128 / 0.22.1+cu128 | 2.15.1 | Blackwell (`sm_120`) and RTX 2080 Ti (`sm_75`) |

Use `cu128` for a mixed Blackwell/Turing server. These are Linux x86_64,
Python 3.11 environments. CUDA 12.8 requires a sufficiently recent NVIDIA driver
(use 570.26 or newer for CUDA 12.8 GA; the reported 595.104.02 driver is newer).
The PyTorch binaries include both GPU architectures; hardware inference must still
be checked on each GPU type. CUDA runtime libraries are installed with the wheels;
a local CUDA compiler/toolkit is not required. Containers must expose the GPU/driver.
`nvidia-smi` reports driver capability, not the environment's CUDA runtime.

The cu128 lock upgrades TensorFlow/Keras to 2.15 because modern PyTorch requires
newer `typing-extensions` than TensorFlow 2.12 permits. It pins the Python 3.11
apiFISH revision `da539a46f0a7e4d0c239a23c4f26596ce7197c73`, which removes
unused pretrained U-Net loaders and their TensorFlow/Addons constraints; the
Gaussian fitter is unchanged. The lock also aligns Addons and JAX/ml-dtypes.
Cellpose 3, Spotiflow, NumPy and the other scientific pins remain unchanged.
The existing CPU/cu118 locks retain their original dependencies.

To update an existing checkout, create a new environment rather than upgrading
an active cu118 installation in place:

```bash
git switch cellpose/spotiflow/environments
git pull --ff-only
UV_HTTP_TIMEOUT=300 bash install_pyhim_cellpose3_spotiflow_uv.sh "$HOME/.venvs/pyhim311-seg-cu128" cu128
source "$HOME/.venvs/pyhim311-seg-cu128/bin/activate"
```

Existing model caches can be reused; no weights need to be downloaded again.
The CUDA wheels require several GB of downloads; `UV_HTTP_TIMEOUT=300` allows
more time for slow transfers.

## Select the inference device

Set `cellpose.device` and/or `spotiflow.device` under `common.segmentedObjects`
(or corresponding per-label overrides):

```json
{
  "mask_3d_method": "cellpose",
  "cellpose": {"device": "auto"},
  "3Dmethod": "spotiflow",
  "spotiflow": {"device": "auto"}
}
```

Merge this into your existing settings; model/diameter/threshold settings still
apply. `cpu` is the default and always uses CPU. `auto` selects CUDA when
PyTorch reports a usable CUDA device, otherwise CPU. `cuda` requires CUDA and
raises a clear error if unavailable. Auto selection chooses the first visible
logical GPU; it does not search for an idle GPU or reserve resources. Runs remain
single-image inference. Select the permitted physical GPU using
`CUDA_VISIBLE_DEVICES` before starting Python; a single visible physical GPU
becomes logical CUDA device 0. Preserve a scheduler-assigned visibility mask
instead of overriding it in a scheduled job. Avoid passing `CUDA_VISIBLE_DEVICES=-1` on a GPU run.

## Verify and run on NVIDIA

```bash
source "$HOME/.venvs/pyhim311-seg-cu128/bin/activate"
unset PYTHONPATH
nvidia-smi
export CUDA_VISIBLE_DEVICES="GPU-YOUR-GPU-UUID"
env -u LD_LIBRARY_PATH -u LD_PRELOAD python - <<'PY'
import torch
print('PyTorch:', torch.__version__, 'CUDA runtime:', torch.version.cuda)
assert torch.cuda.is_available(), 'CUDA unavailable: check driver, visibility and environment'
print('GPU:', torch.cuda.get_device_name(0))
print('Compute capability:', torch.cuda.get_device_capability(0))
print('Compiled architectures:', torch.cuda.get_arch_list())
print('cuDNN:', torch.backends.cudnn.version())
for ndim in (2, 3):
    conv = (torch.nn.Conv2d if ndim == 2 else torch.nn.Conv3d)(1, 4, 3, padding=1).cuda().eval()
    x = torch.ones((1, 1) + (16,) * ndim, device='cuda')
    with torch.inference_mode():
        y = conv(x)
        torch.cuda.synchronize()
    print(f'{ndim}D convolution passed:', tuple(y.shape))
PY

# Keep TensorFlow on CPU while PyTorch uses the selected GPU.
export PYHIM_TENSORFLOW_CPU=1
MPLBACKEND=Agg python -m pyHiM -F /absolute/path/to/dataset -C mask_3d
MPLBACKEND=Agg python -m pyHiM -F /absolute/path/to/dataset -C localize_3d
```

Use the model-cache and weights instructions in the
[Cellpose environment guide](cellpose3_spotiflow_environment.md) and
[Spotiflow guide](../getting_started/tutorials/spotiflow.md). Weights can be
prefetched on CPU and reused on GPU. Watch `nvidia-smi` while inference runs and
check the device logged by each adapter. Smaller Cellpose `batch_size` and
Spotiflow `max_tile_size` can reduce memory demand. `auto` does not silently
retry on CPU after an out-of-memory or kernel/architecture error.

Repeat the checks in a fresh process for a Blackwell UUID and an RTX 2080 Ti UUID.
The standalone check clears external CUDA paths; normal pyHiM commands handle
library initialization automatically. Test real Cellpose/Spotiflow inference with
the normal commands above. Preserve
SLURM-assigned `CUDA_VISIBLE_DEVICES` when running scheduled jobs.

## TensorFlow and StarDist

These CUDA locks enable **PyTorch inference** for Cellpose and Spotiflow; it does
not promise a validated shared TensorFlow/PyTorch GPU runtime. The legacy TensorFlow 2.12.1
has separate CUDA/cuDNN requirements (CUDA 11.8 and cuDNN 8.6 for its tested GPU
configuration). TensorFlow 2.15.1 in the cu128 lock has its own CUDA 12.2/cuDNN 8.9
GPU requirements; it does not gain Blackwell GPU support from the PyTorch wheels.
Different bundled library versions can conflict when both frameworks use a GPU
in one process.

For both CUDA environments, set `PYHIM_TENSORFLOW_CPU=1` on PyTorch GPU runs.
pyHiM then hides GPUs from TensorFlow during startup without hiding them from
PyTorch. StarDist operations in that run use CPU. TensorFlow initialization must
not already have occurred in a notebook or embedded Python process; use a fresh
pyHiM process. The setting is specific to the pyHiM CLI startup.

Existing StarDist GPU use can be investigated separately with a correctly
configured TensorFlow CUDA/cuDNN runtime; unset `PYHIM_TENSORFLOW_CPU` for that
experiment. Installing this PyTorch lock alone is insufficient to validate it.

## CPU execution

```bash
source "$HOME/.venvs/pyhim311-seg-cpu/bin/activate"
unset PYTHONPATH
export CUDA_VISIBLE_DEVICES=-1
export PYHIM_TENSORFLOW_CPU=1
MPLBACKEND=Agg OMP_NUM_THREADS=2 python -m pyHiM -F /absolute/path/to/dataset -C mask_3d
```

Use `device: "cpu"`, or `auto` (which falls back to CPU here). The same applies
to `localize_3d`.

## Regenerate the NVIDIA lock

```bash
uv pip compile --python 3.11 environments/py311-cellpose3-spotiflow-cpu.txt \
  --overrides environments/py311-cellpose3-spotiflow-cu118-overrides.txt \
  --index https://download.pytorch.org/whl/cu118 \
  --index-strategy unsafe-best-match --no-annotate --emit-index-url \
  -o environments/py311-cellpose3-spotiflow-cu118.txt
```

For the Blackwell/Turing environment:

```bash
uv pip compile --python 3.11 environments/py311-cellpose3-spotiflow-cpu.txt \
  --overrides environments/py311-cellpose3-spotiflow-cu128-overrides.txt \
  --default-index https://download.pytorch.org/whl/cu128 \
  --index https://pypi.org/simple --index-strategy unsafe-best-match \
  --no-annotate --emit-index-url \
  -o environments/py311-cellpose3-spotiflow-cu128.txt
```

PyPI is searched before the CUDA index for common dependencies; the exact
`+cu128` pins select the CUDA wheels. Review changes and run `uv pip check`
and the tests after installation. Verify inference on each target GPU before production use.

## Automatic library initialization for normal pyHiM commands

Cellpose GPU testing on an RTX 2080 Ti exposed a mixed-cuDNN failure: standalone
PyTorch convolution succeeded, but importing TensorFlow-dependent pyHiM modules
first caused cuDNN split libraries to resolve incompatible symbols. The normal
CLI now initializes PyTorch before those imports when parameters select a
Cellpose/Spotiflow backend with `device: "cuda"` or `"auto"`.

For Linux CUDA wheels containing bundled cuDNN, pyHiM restarts its interpreter
once with `LD_LIBRARY_PATH` set to the PyTorch wheel's private library directory and, for
modern CUDA wheels, each installed `nvidia/*/lib` directory
and `LD_PRELOAD` removed. The same checkout and CLI arguments are retained. The
parent shell is unchanged. Before importing the image-processing stack, it
executes a small CUDA convolution to load cuDNN's matching components. It restores
RNG state and releases the temporary tensors. A startup message reports the GPU
and cuDNN version. An initialization error stops execution with its underlying
exception instead of proceeding into a conflicting runtime.

CPU and StarDist-only selections do not initialize PyTorch CUDA or restart the
interpreter. `auto` on a machine without usable CUDA falls back to CPU; explicit
`cuda` reports an error. Continue selecting a compatible GPU by UUID and keep
TensorFlow on CPU for this initial shared environment. For example:

```bash
# Once after pulling this update: refresh the console entry point.
uv pip install --python "$VIRTUAL_ENV/bin/python" --no-deps -e .

export CUDA_VISIBLE_DEVICES="GPU-YOUR-COMPATIBLE-GPU-UUID"
export PYHIM_TENSORFLOW_CPU=1
pyhim -F /absolute/path/to/dataset -C mask_3d
# Equivalent module invocation:
python -m pyHiM -F /absolute/path/to/dataset -C mask_3d
```

The manual library-path/convolution wrapper is no longer needed for these CLI
commands. Refreshing the editable install matters because `pyhim` now uses a
bootstrap-aware console entry point. Merely activating an older console script
can retain its previous entry point.

Python API calls to `main([...])` never replace the caller's interpreter. For
PyTorch GPU inference through the API, the caller must provide a compatible
library search path at interpreter startup and call before importing TensorFlow;
the CLI above automates that setup. A notebook/process that already imported TensorFlow cannot safely
unload its CUDA libraries; pyHiM reports that constraint rather than restarting
or terminating the caller.

This change is covered by configuration, restart-environment, import-order,
idempotence and CPU-fallback tests without GPU hardware. Hardware confirmation
of the integrated startup still needs to be performed on the target machine.
The preceding manual warmup workaround was confirmed by a user to complete
Cellpose 3D inference and save masks on an RTX 2080 Ti.
