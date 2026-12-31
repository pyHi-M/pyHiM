# Environment

## Source code

Code and issues are hosted on GitHub in [pyHi-M/pyHiM repository](https://github.com/pyHi-M/pyHiM).
If you want to contribute with code, checkout: [development process page](./dev_process.md).

## Dependencies

*pyHiM* relies on [apiFISH](https://github.com/apiFISH/apiFISH) for the 3D localization of barcodes. In future, more `pyHiM` common functions will be progressively moved to apiFISH to provide a commnon API for FISH-based analysis. If you develop *pyHiM*, you will need to install apiFISH using the following guide: [how work with apiFISH](./work_with_apifish.md).

Main *pyHiM* dependencies:
- [Astropy](https://www.astropy.org/)
- [scikit-image](https://scikit-image.org/)
- [starDist](https://github.com/stardist/stardist)

Dependencies needed to locally build the `readthedocs` documentation website:
- [Sphinx](https://www.sphinx-doc.org/en/master/)
- [Read the Docs](https://readthedocs.org/)

## Development editor

The development editor choice is up to you, we list here two editors suitable for *pyHiM* development in Python:
- [Spyder](https://www.spyder-ide.org/) is popular in scientist community
- [VSCode](https://code.visualstudio.com/) is popular in developer community

## Analysis tools

- [`black`](https://pypi.org/project/black/): Linter to apply an auto format for [PEP8](https://www.python.org/dev/peps/pep-0008/).
- [`pylint`](https://pypi.org/project/pylint/): A Python static code analysis tool.

## CPU and NVIDIA GPU environments

The default environment uses CPU for Cellpose and Spotiflow unless a GPU device is selected with a compatible CUDA environment. On Linux x86_64, create a CUDA environment
in a new path with the installer from the repository root:

```bash
bash install_pyhim_uv.sh .venv-gpu cu128
# Alternative for older GPUs: bash install_pyhim_uv.sh .venv-gpu cu118
source .venv-gpu/bin/activate
```

The installer refuses existing paths. CUDA downloads require several GB and a
compatible NVIDIA driver. The `cu128` wheels include Blackwell and Turing
architectures; `cu118` does not support Blackwell. For CUDA 12.8 GA use driver
570.26 or newer. `nvidia-smi` reports the driver capability, while the PyTorch
wheel provides its CUDA runtime. A local CUDA toolkit is not required. GPU
execution must be verified on each target machine.

### Select the inference device

Merge these selections into `common.segmentedObjects` in your existing
`parameters.json`, retaining the other settings:

```json
{
  "mask_3d_method": "cellpose",
  "cellpose": {"device": "auto"},
  "3Dmethod": "spotiflow",
  "spotiflow": {"device": "auto"}
}
```

`cpu` uses the CPU, `auto` selects a visible CUDA device when available and
otherwise uses CPU, and `cuda` requires CUDA and reports an error if unavailable.
`auto` chooses the first visible logical GPU; it does not reserve a GPU. Set
`CUDA_VISIBLE_DEVICES` before starting Python if you need to choose a device.
Preserve the visibility mask supplied by a scheduler, and do not set it to `-1`
for a GPU run. See the [Cellpose](../getting_started/tutorials/cellpose.md) and
[Spotiflow](../getting_started/tutorials/spotiflow.md) tutorials for complete
settings and [model downloads](../getting_started/quick_install.md#downloading-and-configuring-ai-models).

### Verify and run on NVIDIA

Activate the CUDA environment and check the driver and PyTorch installation.
If a scheduler assigns the GPU, retain its `CUDA_VISIBLE_DEVICES` value. Otherwise,
optionally set it to an appropriate GPU UUID shown by `nvidia-smi -L`.

```bash
source .venv-gpu/bin/activate
nvidia-smi
# Optional outside a scheduler: export CUDA_VISIBLE_DEVICES="GPU-YOUR-GPU-UUID"
env -u PYTHONPATH -u LD_LIBRARY_PATH -u LD_PRELOAD python - <<'PYCODE'
import torch

print("PyTorch:", torch.__version__, "CUDA runtime:", torch.version.cuda)
assert torch.cuda.is_available(), "CUDA unavailable: check driver, visibility and environment"
print("GPU:", torch.cuda.get_device_name(0))
print("Compute capability:", torch.cuda.get_device_capability(0))
print("Compiled architectures:", torch.cuda.get_arch_list())
print("cuDNN:", torch.backends.cudnn.version())
for ndim in (2, 3):
    conv = (torch.nn.Conv2d if ndim == 2 else torch.nn.Conv3d)(1, 4, 3, padding=1).cuda().eval()
    x = torch.ones((1, 1) + (16,) * ndim, device="cuda")
    with torch.inference_mode():
        y = conv(x)
        torch.cuda.synchronize()
    print(f"{ndim}D convolution passed:", tuple(y.shape))
PYCODE
```

These checks confirm PyTorch can execute simple operations on the selected GPU;
they do not verify model accuracy or the full pyHiM pipeline. Next, with models
cached and `parameters.json` configured as above, run on a representative dataset:

```bash
# Keep TensorFlow on CPU while PyTorch uses the selected GPU.
export PYHIM_TENSORFLOW_CPU=1
env -u PYTHONPATH MPLBACKEND=Agg pyhim -F /absolute/path/to/dataset -C mask_3d
env -u PYTHONPATH MPLBACKEND=Agg pyhim -F /absolute/path/to/dataset -C localize_3d
```

Watch `nvidia-smi` during inference and check each backend's logged device.
The commands require the usual input data and preprocessing. Lower Cellpose
`batch_size` or Spotiflow `max_tile_size` if GPU memory is insufficient.
`auto` does not retry on CPU after an out-of-memory or kernel error. Repeat the
checks for each type of GPU you intend to use.

### TensorFlow and StarDist

The CUDA environments support PyTorch inference for Cellpose and Spotiflow.
Set `PYHIM_TENSORFLOW_CPU=1` for these pyHiM CLI runs so TensorFlow and StarDist
stay on CPU; TensorFlow GPU execution has separate CUDA and cuDNN requirements.
Start a fresh process: the setting cannot undo TensorFlow initialization in an
existing notebook kernel. The CLI prepares its CUDA library paths for selected
PyTorch GPU backends. Python API calls do not restart the caller, which must
provide a compatible library search path before importing TensorFlow.
