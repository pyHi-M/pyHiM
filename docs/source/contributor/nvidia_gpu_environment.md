# CPU and NVIDIA GPU environments

The same `cellpose/spotiflow/environments` branch supports CPU and experimental
NVIDIA execution for Cellpose 3 and Spotiflow. Both package installation and
backend device selection matter. The CUDA lock has been resolved, but GPU
execution has not been verified on NVIDIA hardware in the development workspace.

## Install alongside an existing pyHiM installation

Use a new checkout and new environment paths. With uv installed:

```bash
mkdir -p "$HOME/Repositories"
cd "$HOME/Repositories"
git clone --branch cellpose/spotiflow/environments --recurse-submodules \
  https://github.com/pyHi-M/pyHiM.git pyHiM-segmentation
cd pyHiM-segmentation

# Choose CPU, NVIDIA, or install both in separate paths.
bash install_pyhim_cellpose3_spotiflow_uv.sh "$HOME/.venvs/pyhim311-seg-cpu" cpu
bash install_pyhim_cellpose3_spotiflow_uv.sh "$HOME/.venvs/pyhim311-seg-cu118" cu118
```

The installer refuses existing environment paths. CPU remains its default when
its second argument is omitted. Each environment installs the same checkout in
editable mode: code edits affect both, while installed libraries remain separate.
Your original installation should use its original checkout and environment.

The CUDA lock uses PyTorch 2.1.2+cu118 and torchvision 0.16.2+cu118, retaining the
other CPU package pins and adding Triton. CUDA PyTorch wheels include their
runtime libraries; an NVIDIA driver is still required on the host. A local CUDA
compiler/toolkit is not required for these inference wheels. Use Linux x86_64,
Python 3.11 and a driver suitable for CUDA 11.8 (520.61.05 or newer is a
conservative baseline). Driver compatibility alone does not ensure GPU
architecture support: very recent NVIDIA architectures may require a newer
PyTorch/CUDA stack than these pins. Containers must expose the GPU/driver too.
`nvidia-smi` reports driver capability, not a locally installed CUDA toolkit.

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
source "$HOME/.venvs/pyhim311-seg-cu118/bin/activate"
unset PYTHONPATH
nvidia-smi
export CUDA_VISIBLE_DEVICES=0
python - <<'PY'
import torch
print('PyTorch:', torch.__version__, 'CUDA runtime:', torch.version.cuda)
assert torch.cuda.is_available(), 'CUDA unavailable: check driver, visibility and environment'
print('GPU:', torch.cuda.get_device_name(0))
x = torch.ones((32, 32), device='cuda')
print('GPU allocation/computation:', (x @ x).sum().item())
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

## TensorFlow and StarDist

This CUDA lock enables **PyTorch inference** for Cellpose and Spotiflow; it does
not promise a validated shared TensorFlow/PyTorch GPU runtime. TensorFlow 2.12.1
has separate CUDA/cuDNN requirements (CUDA 11.8 and cuDNN 8.6 for its tested GPU
configuration). Different bundled library versions can conflict when both
frameworks use a GPU in one process.

For this initial environment, set `PYHIM_TENSORFLOW_CPU=1` on PyTorch GPU runs.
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

Review changes and verify runtime on the target GPU before production use.

## Automatic library initialization for normal pyHiM commands

Cellpose GPU testing on an RTX 2080 Ti exposed a mixed-cuDNN failure: standalone
PyTorch convolution succeeded, but importing TensorFlow-dependent pyHiM modules
first caused cuDNN split libraries to resolve incompatible symbols. The normal
CLI now initializes PyTorch before those imports when parameters select a
Cellpose/Spotiflow backend with `device: "cuda"` or `"auto"`.

For Linux CUDA wheels containing bundled cuDNN, pyHiM restarts its interpreter
once with `LD_LIBRARY_PATH` set to the PyTorch wheel's private library directory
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
