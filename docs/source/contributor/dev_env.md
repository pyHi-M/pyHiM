# Environment

## Source code

Code and issues are hosted on GitHub in [pyHi-M/pyHiM repository](https://github.com/pyHi-M/pyHiM).

If you want to contribute with code, checkout: [development process page](./dev_process.md).

If you develop *pyHiM*, you will need to install apiFISH using the following guide: [how to work with apiFISH](./work_with_apifish.md).

## Development editor

The development editor choice is up to you, we list here two editors suitable for *pyHiM* development in Python:
- [Spyder](https://www.spyder-ide.org/) is popular in scientist community
- [VSCode](https://code.visualstudio.com/) is popular in developer community

## Analysis tools

- [`black`](https://pypi.org/project/black/): Linter to apply an auto format for [PEP8](https://www.python.org/dev/peps/pep-0008/).
- [`pylint`](https://pypi.org/project/pylint/): A Python static code analysis tool.

## Verify and run on NVIDIA GPUs

### Install and activate a CUDA environment

Use the `cu128` environment for CUDA 12.8, including Blackwell GPUs. Use
`cu118` for compatible older GPUs. Both require a compatible NVIDIA driver.
For CUDA 12.8 GA, use driver 570.26 or newer. From the repository root, activate
the environment you created in the [installation guide](../getting_started/quick_install.md#nvidia-gpu-with-cellpose-or-spotiflow):

```bash
source .venv-gpu/bin/activate
nvidia-smi
```

### Select a GPU

If a scheduler assigns your GPU, use its `CUDA_VISIBLE_DEVICES` setting. On an
unmanaged machine, list the devices and copy the full UUID of the GPU you want:

```bash
nvidia-smi --query-gpu=index,name,uuid --format=csv
# Replace the placeholder with the UUID from the listing, including GPU-.
export CUDA_VISIBLE_DEVICES="GPU-your-uuid"
```

Run the export in the same terminal or job script that launches pyHiM. When only
one GPU is visible, PyTorch calls it `cuda:0` regardless of its host index.
On an unmanaged machine, use `unset CUDA_VISIBLE_DEVICES` to restore access to
all GPUs if you previously set it. A value of `-1` hides the GPUs.

### Verify PyTorch on the selected GPU

Run this check in the same terminal. It prints the selected device and tests
2D and 3D GPU operations. The library path changes apply only to this check.

```bash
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

### Configure and run pyHiM

Download the models and set the cache paths in the terminal or job script that
will run pyHiM. [Model setup](../getting_started/quick_install.md#downloading-and-configuring-ai-models)

Merge these entries into the existing `common.segmentedObjects` object in
`parameters.json`. Set the entries for the backend you use, and check any label
overrides for conflicting settings.

```json
{
  "mask_3d_method": "cellpose",
  "cellpose": {"device": "cuda"},
  "_3Dmethod": "spotiflow",
  "spotiflow": {"device": "cuda"}
}
```

`"cuda"` requires a GPU. Use `"auto"` to allow CPU fallback if CUDA is
unavailable, or `"cpu"` to force CPU use.

For these CLI runs, set `PYHIM_TENSORFLOW_CPU=1` to keep TensorFlow and StarDist
on CPU while Cellpose and Spotiflow use PyTorch on the GPU. The CUDA installer
provides the PyTorch runtime. TensorFlow GPU execution requires a separate
compatible setup. `MPLBACKEND=Agg` enables plotting on a headless machine.
Activate the CUDA environment and set these variables before starting pyHiM.
The CLI configures its CUDA library paths for the selected PyTorch backend.

```bash
export PYHIM_TENSORFLOW_CPU=1
env -u PYTHONPATH MPLBACKEND=Agg pyhim -F /absolute/path/to/dataset -C mask_3d
env -u PYTHONPATH MPLBACKEND=Agg pyhim -F /absolute/path/to/dataset -C localize_3d
```

Run the command for your backend on a dataset with the required preprocessing
outputs. Confirm the backend logs report `cuda` and monitor GPU usage with
`nvidia-smi` in another terminal. Repeat the check on each GPU type you use.
