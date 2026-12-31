# Python 3.11 environment for Cellpose 3 and Spotiflow

This optional environment is based on the Python 3.11 pyHiM installation. It adds Cellpose 3.1.1.3 and
Spotiflow 0.6.5. Its common scientific selection is now preserved separately in
`environments/py311-cellpose3-spotiflow-base.txt`, including Matplotlib 3.10.8.
The general `requirements-py311-resolved.txt` has a newer scientific selection.
The standard Python 3.11 environment installed from that file remains available
without Cellpose or Spotiflow; it continues to use StarDist and the existing
localization methods. Install one of the separate CPU/CUDA environments only
when you want the optional backends. Cellpose 3 is an optional `mask_3d` backend;
Spotiflow is an optional `localize_3d` backend.

The lock file `environments/py311-cellpose3-spotiflow-cpu.txt` targets **Python
3.11 on Linux x86_64, CPU execution**. It pins the apiFISH and traceratops Git
dependencies to commits instead of following their development branches.
Other platforms and CUDA builds require separate validation. Cellpose 4 will
need its own environment because Cellpose 3 and 4 are versions of the same
installed package.

## Environment selections and package versions

All three optional locks target Python 3.11 on Linux x86_64. The CPU lock has
the broadest hardware compatibility. The CUDA locks select PyTorch wheels for
the named CUDA runtime; the host still needs a compatible NVIDIA driver.

| Environment selection | Cellpose | Spotiflow | PyTorch / torchvision | TensorFlow / Keras | Intended use |
|---|---:|---:|---|---|---|
| Standard `requirements-py311-resolved.txt` install | — | — | — | 2.12.1 / 2.12.0 | StarDist and existing pyHiM detectors; no optional ML backends |
| `py311-cellpose3-spotiflow-cpu.txt` | 3.1.1.3 | 0.6.5 | 2.1.2+cpu / 0.16.2+cpu | 2.12.1 / 2.12.0 | CPU |
| `py311-cellpose3-spotiflow-cu118.txt` | 3.1.1.3 | 0.6.5 | 2.1.2+cu118 / 0.16.2+cu118 | 2.12.1 / 2.12.0 | RTX 2080 Ti class; not Blackwell |
| `py311-cellpose3-spotiflow-cu128.txt` | 3.1.1.3 | 0.6.5 | 2.7.1+cu128 / 0.22.1+cu128 | 2.15.1 / 2.15.1 | Blackwell and Turing wheel architectures |

These are pinned environment selections, not separate pyHiM package releases.
The standard install remains the no-Cellpose/Spotiflow option. CUDA wheel
architecture support does not demonstrate working GPU inference; use the
hardware checks in the [NVIDIA guide](nvidia_gpu_environment.md) first.

## Install alongside your working pyHiM

Use a separate checkout and a new environment. The following commands do not
change your working checkout, Conda environment, `.venv`, or shell startup files.
Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first if
needed. uv can download Python 3.11 automatically.

```bash
mkdir -p "$HOME/Repositories"
cd "$HOME/Repositories"
git clone --branch cellpose/spotiflow/environments --recurse-submodules \
  https://github.com/pyHi-M/pyHiM.git pyHiM-cellpose3-spotiflow
cd pyHiM-cellpose3-spotiflow

bash install_pyhim_cellpose3_spotiflow_uv.sh \
  "$HOME/.venvs/pyhim311-cellpose3-spotiflow"
source "$HOME/.venvs/pyhim311-cellpose3-spotiflow/bin/activate"
```

The installer refuses to overwrite an existing path. Choose another new path
for another experiment. It installs the complete locked environment, an editable
copy of this checkout, and checks dependency consistency and mixed imports.
It does not download pretrained Cellpose or Spotiflow models.

Older pyHiM installations sometimes set a global `PYTHONPATH`. Clear it for
commands below so it cannot load code from your working installation:

```bash
env -u PYTHONPATH python -c \
  "import sys, pyHiM; print(sys.executable); print(pyHiM.__file__)"
env -u PYTHONPATH pyhim --help
uv pip check --python "$VIRTUAL_ENV/bin/python"
```

Check that both paths point to the new environment/checkout. Run commands from
this checkout's root. The older `environment.yml` and `install_pyhim_uv.sh`
describe a different setup; use the new installer for this experiment.

## Run the tests

```bash
git submodule update --init --recursive

# Fast checks of Cellpose, Spotiflow, and StarDist in the same process.
# No external model weights are needed.
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg OMP_NUM_THREADS=2 \
  python -m pytest tests/test_segmentation_environment.py -q

# Run the full pyHiM suite with the optional dependencies installed.
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg OMP_NUM_THREADS=2 \
  TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 \
  python -m pytest tests/ -q
```

The focused checks execute an untrained Cellpose 3 model and small untrained
Spotiflow models in 2D and 3D. They verify execution, dimensions, and output
types, not detection accuracy. Backend adapter and pipeline tests cover the
integration with pyHiM; the full suite also exercises bundled StarDist models.
The optional model-execution checks skip when Cellpose or Spotiflow is absent,
so the standard Python 3.11 environment can still run the suite.

Pretrained model inference on representative DAPI/DNA-FISH data and GPU
coexistence remain separate validation steps. Cellpose downloads its models
from `www.cellpose.org`; Spotiflow 0.6.5 downloads them from GitHub releases.
Those downloads need network access and a writable cache. These environment
tests do not establish that the backends are integrated into pyHiM commands.

## Optional: install pyHiM first, add the tools later

Instead of the installer above, use the same lock as constraints to create
a base environment without Cellpose, Spotiflow, or their unneeded dependencies:

```bash
pyhim_seg_env="$HOME/.venvs/pyhim311-segmentation-staged"
# Pick a path that does not exist; keep your working environment intact.
uv venv --python 3.11 "$pyhim_seg_env"
uv pip install --python "$pyhim_seg_env/bin/python" \
  --index-strategy unsafe-best-match \
  -c environments/py311-cellpose3-spotiflow-cpu.txt -e . traceratops pytest
uv pip check --python "$pyhim_seg_env/bin/python"
```

When ready, install the complete environment into that same experimental path:

```bash
uv pip install --python "$pyhim_seg_env/bin/python" \
  --index-strategy unsafe-best-match \
  -r environments/py311-cellpose3-spotiflow-cpu.txt -e .
uv pip check --python "$pyhim_seg_env/bin/python"
source "$pyhim_seg_env/bin/activate"
```

Then run the tests above. This second step uses the full lock rather than an
unconstrained `pip install cellpose spotiflow`, which could select Cellpose 4
or incompatible versions of shared dependencies.

## Why these versions

| Component | Locked version | Reason |
|---|---|---|
| TensorFlow / Keras | 2.12.1 / 2.12.0 | Preserve this environment's tested StarDist/apiFISH stack |
| NumPy / typing-extensions | 1.24.3 / 4.5.0 | Preserve TensorFlow 2.12's constraints |
| PyTorch / torchvision | 2.1.2+cpu / 0.16.2+cpu | Matched pair compatible with those constraints |
| Cellpose / Spotiflow | 3.1.1.3 / 0.6.5 | First combined environment under evaluation |
| OpenCV headless | 4.11.0.86 | OpenCV 4.12 requires NumPy 2 on Python 3.11 |
| Lightning | 2.5.2 | Compatible with the selected PyTorch and typing-extensions |
| Zarr | 2.18.7 | Retain the Zarr 2 API used by this Spotiflow environment |
| Matplotlib | 3.10.8 | Avoid deprecation warnings from Matplotlib 3.8.4 with PyParsing 3.3.3 |

The CPU PyTorch index is recorded in the lock file. The uv install commands use
`unsafe-best-match` because that index also mirrors packages such as certifi
and tqdm; uv must consider PyPI to find the exact locked versions. The full
installation pins every dependency and both Git revisions.

For GPU execution, use the separate `cu128` lock for Blackwell and RTX 2080 Ti,
or the legacy `cu118` lock for RTX 2080 Ti. See the
[CPU/NVIDIA installation guide](nvidia_gpu_environment.md). Do not replace the
CPU pins in place with the latest PyTorch or `tensorflow[and-cuda]`; each stack
has its own matching dependencies and should be installed in a new environment.

## Regenerate the lock

From the repository root, with uv and Python 3.11 available:

```bash
uv pip compile --python 3.11 \
  environments/py311-cellpose3-spotiflow.in \
  --overrides environments/py311-cellpose3-spotiflow-overrides.txt \
  --index https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match --no-emit-package pyhim \
  --no-annotate --emit-index-url \
  -o environments/py311-cellpose3-spotiflow-cpu.txt
```

Review changes to the Git commit pins and all package versions, then reinstall
in a fresh environment and rerun the full suite. The override file pins the
tested Git revisions and Matplotlib version while the input includes the
separate `environments/py311-cellpose3-spotiflow-base.txt` selection. This avoids
implicitly upgrading optional environments when the general requirements change.
The generated lock omits pyHiM itself so the installer can explicitly select
the intended editable checkout.

TensorFlow 2.12.1 still emits a Python 3.11 `sre_constants` deprecation from
its own import code. It is an upstream warning; this environment retains
TensorFlow 2.12.1 for compatibility with its tested StarDist/apiFISH stack.

## Return to your working installation

```bash
deactivate
# Activate your usual pyHiM environment and return to its original checkout.
```

The experimental checkout/environment can remain on disk for comparisons.

## 3D segmentation interface

`imageProcessing/segmentation3D.py` defines `Segmentation3D`. The mask and
localization pipelines delegate segmentation to this class and retain their
existing preprocessing, alignment, measurements and saving. Gaussian fitting is
the default; `spotiflow.coordinate_mode: "native"` skips it and exports native
subpixel coordinates. See the [Spotiflow tutorial](../getting_started/tutorials/spotiflow.md).
Mask methods return the existing `(foreground, labels)` tuple in ZYX
coordinates. Source methods return volumes for StarDist/thresholding or a
`PointDetections3D` result for Spotiflow. For localization with StarDist, both
volume entries remain the same labeled array, as before.

Select algorithms in the `segmentedObjects` section of `parameters.json`
(including per-label overrides):

```json
{
  "mask_3d_method": "stardist",
  "3Dmethod": "stardist"
}
```

`mask_3d_method` defaults to `stardist`; `3Dmethod` retains its existing default
and also supports the existing `thresholding` localization algorithm. Unknown
methods raise a descriptive error. Cellpose 3 is available for masks as described
below. See the [Spotiflow localization guide](../getting_started/tutorials/spotiflow.md).


## Cellpose 3 masks

Set `common.segmentedObjects.mask_3d_method` to `"cellpose"` (or use the
corresponding per-label override). StarDist remains the default. Example
`segmentedObjects` settings:

```json
{
  "mask_3d_method": "cellpose",
  "cellpose": {
    "model_type": "nuclei",
    "pretrained_model": null,
    "diameter": 30.0,
    "cellprob_threshold": 0.0,
    "min_size": 15,
    "batch_size": 1,
    "device": "cpu"
  }
}
```

All settings shown are defaults. Diameter is in XY pixels, must be positive,
and should be tuned to the nuclei in your images; size is not automatically
estimated in 3D. `min_size` is Cellpose's minimum object size; `batch_size`
controls inference patch batches. `cellprob_threshold` is a model score,
not a calibrated probability. Cellpose's `flow_threshold` does not apply to
3D inference and is not exposed here. Unknown options raise errors.

The adapter uses grayscale 3D inference and Cellpose normalization. Anisotropy
is computed as `pixelSizeZ * zBinning / pixelSizeXY`, after Z subsampling.
It returns foreground and instance arrays in the input ZYX coordinates.
Touching instances retain separate IDs; IDs are renumbered consecutively
before saving. Saved 3D NPY masks, 2D maximum projections, names and plots
use the existing mask pipeline. The existing StarDist relabeling is retained.
The default lock supports CPU. Experimental CUDA 11.8 (legacy) and CUDA 12.8
(Blackwell and RTX 2080 Ti) locks are available; see
[CPU/NVIDIA installation and device selection](nvidia_gpu_environment.md).
A model is reused for successive images within the same Mask3D instance.

### Weights and offline use

Weights are **not included in the Cellpose package**. Selecting a built-in
model such as `nuclei` or `cyto3` downloads its weights on first use from
`https://www.cellpose.org/models`, and subsequent runs use the cache at
`~/.cellpose/models`. Set `CELLPOSE_LOCAL_MODELS_PATH` before starting Python
to choose a writable cache. To retain it across terminal sessions, add the export
to `~/.bashrc` (Bash) or `~/.zshrc` (Zsh), following the
[installation environment-variable instructions](../getting_started/quick_install.md#optional-cellpose-3-and-spotiflow-environments).
Batch jobs must export it explicitly. You can prefetch the default model in your active
experimental environment:

```bash
export CELLPOSE_LOCAL_MODELS_PATH="$HOME/.cache/pyhim-cellpose/models"
python -c 'from cellpose import models; models.CellposeModel(gpu=False, model_type="nuclei")'
```

For offline inference, transfer a compatible Cellpose 3 weights file to the
machine and set `cellpose.pretrained_model` to its absolute path. This takes
precedence over `model_type`. Missing files and unknown built-in model names
raise errors rather than falling back to another model. A failed download
requires checking network access to the model host or supplying local weights.

Run the adapter and saved-output checks with:

```bash
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg OMP_NUM_THREADS=2 \
  python -m pytest tests/test_cellpose_masks.py -q
```

These automated tests use controlled model outputs and need no weights download.
They verify configuration, voxel geometry and saved instance IDs. Pretrained
segmentation quality on representative DAPI images must be assessed separately.


## Updating an existing experimental environment for Spotiflow

The coordinated traceratops update provides confidence filtering and plots.
pyHiM also supports older traceratops table factories by appending the probability
column itself, so existing environments can still export localizations. After
pulling this branch, activate your experimental environment and update from the
lock (the installer refuses existing paths):

```bash
uv pip install --python "$VIRTUAL_ENV/bin/python" \
  --index-strategy unsafe-best-match \
  -r environments/py311-cellpose3-spotiflow-cpu.txt -e .
uv pip check --python "$VIRTUAL_ENV/bin/python"
```

The lock pins the traceratops probability-schema commit so this works before
its PR is merged. See [Spotiflow settings, coordinates and probabilities](../getting_started/tutorials/spotiflow.md).
