# Environment

## Source code

Code and issues are hosted on GitHub in [pyHi-M/pyHiM repository](https://github.com/pyHi-M/pyHiM).

If you want to contribute with code, checkout: [development process page](./dev_process.md).

If you develop *pyHiM*, you will need to install apiFISH using the following guide: [how work with apiFISH](./work_with_apifish.md).

## Development editor

The development editor choice is up to you, we list here two editors suitable for *pyHiM* development in Python:
- [Spyder](https://www.spyder-ide.org/) is popular in scientist community
- [VSCode](https://code.visualstudio.com/) is popular in developer community

## Analysis tools

- [`black`](https://pypi.org/project/black/): Linter to apply an auto format for [PEP8](https://www.python.org/dev/peps/pep-0008/).
- [`pylint`](https://pypi.org/project/pylint/): A Python static code analysis tool.

## Verify and run on NVIDIA GPUs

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

To verify the GPU is being used, watch `nvidia-smi` during inference and check each backend's logged device.

### TensorFlow and StarDist

The CUDA environments support PyTorch inference for Cellpose and Spotiflow.
Set `PYHIM_TENSORFLOW_CPU=1` for these pyHiM CLI runs so TensorFlow and StarDist
stay on CPU.

