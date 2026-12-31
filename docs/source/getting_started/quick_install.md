# Installation

Install pyHiM with Python 3.11, Cellpose 3 and Spotiflow using Git and [uv](https://docs.astral.sh/uv/getting-started/installation/). The default environment also supports StarDist and the built-in spot detector. The recorded environments target Linux x86_64; see [Environment](../contributor/dev_env.md) for CPU and NVIDIA choices and GPU verification.

## Install

```bash
git clone --branch development-python3.11 https://github.com/pyHi-M/pyHiM.git
cd pyHiM
uv python install 3.11
bash install_pyhim_uv.sh
source .venv/bin/activate
env -u PYTHONPATH pyhim --help
```

After the Python 3.11 branch merges, select `development` instead. The installer accepts an unused destination and backend (`cpu`, `cu118`, or `cu128`), for example `bash install_pyhim_uv.sh .venv-gpu cu128`. It refuses existing paths. The CPU environment is the default. CUDA packages need additional disk space and a compatible NVIDIA driver. See [Environment](../contributor/dev_env.md) before choosing a GPU environment.

A smaller Python 3.11 environment without Cellpose or Spotiflow remains available through `bash install_pyhim_standard_uv.sh .venv-standard`. It uses `requirements-py311-resolved.txt`, which contains moving Git dependencies and is not an immutable lockfile. Run commands from the repository root because that file includes `-e .`.

For tests, initialize the dataset submodule and use the selected environment:

```bash
git submodule update --init --recursive
env -u PYTHONPATH uv pip check --python .venv/bin/python
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg .venv/bin/python -m pytest tests/ -q
```

The installer checks dependencies and imports. The dataset is a Git submodule. Avoid persistent `PYTHONPATH` entries pointing to another checkout; `env -u PYTHONPATH` clears them for one command.

## Using Python 3.9 alongside Python 3.11

You can retain separate environments such as `.venv-py39` and `.venv` in the same repository. Activate the environment for the branch you intend to run and switch to its corresponding branch first. Pulling code or switching branches does not upgrade the packages in either environment. For example:

```bash
git switch development-python3.11
source .venv/bin/activate
python -c 'import sys, pyHiM; print(sys.executable, sys.version, pyHiM.__file__)'
deactivate
# Switch to the older branch before activating its existing environment.
git switch master
source .venv-py39/bin/activate
python -c 'import sys, pyHiM; print(sys.executable, sys.version, pyHiM.__file__)'
```

Both environments use editable source from the current checkout, so switching branches changes the code imported by both. Use separate checkouts if both versions must run simultaneously. The historical installer on `master` removes `.venv` automatically; do not run it over an existing environment. Its Python 3.9 package selection has not been validated here. Preserve an existing 3.9 environment or follow the installation instructions for the older release.

## Models and configuration

The installer installs the Python packages, but not their pretrained weights.
Cellpose and Spotiflow download models on first use; prefetch them while you
have network access. The following commands assume the default environment is
active (`source .venv/bin/activate`).

### Set model cache locations

Choose writable directories and set both variables **before** starting pyHiM,
Python or a notebook kernel:

```bash
export CELLPOSE_LOCAL_MODELS_PATH="$HOME/.cache/pyhim-cellpose/models"
export SPOTIFLOW_CACHE_DIR="$HOME/.cache/pyhim-spotiflow"
mkdir -p "$CELLPOSE_LOCAL_MODELS_PATH" "$SPOTIFLOW_CACHE_DIR"
printf 'Cellpose: %s\nSpotiflow: %s\n' "$CELLPOSE_LOCAL_MODELS_PATH" "$SPOTIFLOW_CACHE_DIR"
```

These exports apply to the current shell and its child processes. To reuse them
in new interactive shells, add the two `export` lines to `~/.bashrc` for Bash or
`~/.zshrc` for Zsh, then open a new terminal or source the corresponding file.
Batch jobs and services may not read those files: export the variables in the
job script or service environment. The installer does not change shell startup
files. Restart an existing notebook kernel after setting its environment.

Without these variables Cellpose uses `~/.cellpose/models` and Spotiflow uses
`~/.spotiflow/models`. Spotiflow appends `models` to the configured directory
unless it already ends in `models`. To reuse existing weights, point the variables
to the existing caches instead of downloading again. Caches can be shared by
CPU and GPU environments when they are accessible to the process.

### Download the models

With the environment active and the cache variables set, prefetch the default
models on CPU:

```bash
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=-1 python - <<'PYCODE'
from cellpose import models
from spotiflow.model import Spotiflow

cellpose_model = models.CellposeModel(gpu=False, model_type="nuclei")
print("Cellpose weights:", cellpose_model.pretrained_model)
Spotiflow.from_pretrained("smfish_3d", map_location="cpu")
print("Spotiflow smfish_3d loaded")
PYCODE
```

Cellpose downloads from `https://www.cellpose.org/models`; Spotiflow downloads
from GitHub releases. Later runs reuse the cached weights. For offline use,
transfer a compatible Cellpose 3 weights file and set `cellpose.pretrained_model`
to its absolute path; for Spotiflow transfer the complete model folder and set
`spotiflow.model_path`. See [Cellpose](tutorials/cellpose.md) and
[Spotiflow](tutorials/spotiflow.md) for the `parameters.json` settings, other
model choices, and execution examples.
