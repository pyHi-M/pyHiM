# Installation

Install [Git](https://git-scm.com/downloads) and
[uv](https://docs.astral.sh/uv/getting-started/installation/) first. The commands
below use Bash on Linux x86_64.

## Clone pyHiM

```bash
mkdir -p "$HOME/Repositories"
cd "$HOME/Repositories"
git clone --branch development https://github.com/pyHi-M/pyHiM.git
cd pyHiM
```

If you already have the desired version checked out, open a terminal in that
repository and run one of the installers below.

## Choose an environment

### CPU with Cellpose and Spotiflow

This is the default installation. It includes StarDist, Cellpose 3 and
Spotiflow. uv provides Python 3.11 when needed.

```bash
bash install_pyhim_uv.sh
source .venv/bin/activate
```

### CPU without Cellpose or Spotiflow

Choose this option to use StarDist and the built-in spot detector without
installing Cellpose or Spotiflow.

```bash
bash install_pyhim_standard_uv.sh .venv-standard
source .venv-standard/bin/activate
```

### NVIDIA GPU with Cellpose or Spotiflow

Choose a compatible CUDA environment and follow the GPU setup and verification
instructions. [Environment](../contributor/dev_env.md#verify-and-run-on-nvidia-gpus)

```bash
bash install_pyhim_uv.sh .venv-gpu cu128
source .venv-gpu/bin/activate
```

### Environment activation

Activate the chosen environment in each new terminal before running pyHiM. 

Activation makes the installed commands available without edits to shell startup files.

For instance, for a default installation:

```bash
source .venv/bin/activate
```

Change `.venv` to other environment names when needed (see above non-default installations).

## Check the installation

With the environment active, check that pyHiM starts and that the dependencies
are compatible:

```bash
env -u PYTHONPATH pyhim --help
uv pip check --python "$(command -v python)"
```

If you set `PYTHONPATH` for an older installation, `env -u PYTHONPATH` clears
it for this command so Python uses the selected environment.

To run the tests, initialize the dataset submodule from the repository root:

```bash
git submodule update --init --recursive
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg python -m pytest tests/ -q
```

## Environment for Python 3.9 (older versions of pyHiM)

To use an older version of pyHiM with Python 3.9, install it in a separate checkout:

```bash
cd "$HOME/Repositories"
git clone --branch master https://github.com/pyHi-M/pyHiM.git pyHiM-py39
cd pyHiM-py39
uv python install 3.9
uv venv --python 3.9 .venv-py39
env -u PYTHONPATH uv pip install --python .venv-py39/bin/python \
  -e . 'numpy==1.26.4' 'tensorflow==2.19.0' \
  'traceratops @ git+https://github.com/pyHi-M/traceratops.git@v1.0.1'
env -u PYTHONPATH uv pip check --python .venv-py39/bin/python
```

Activate the environment from the checkout for the version you want to run:

```bash
source .venv-py39/bin/activate
env -u PYTHONPATH pyhim --help
```

## Downloading and configuring AI models

### StarDist models

pyHiM includes its trained StarDist models in `src/stardist_models`. The default models are selected automatically for mask segmentation and spot localization, so no additional download or environment variable is needed. To check the files, run `ls src/stardist_models` from the repository root. See [StarDist models](tutorials/stardist.md) to use your own trained model.

### Cellpose and Spotiflow models

With your Cellpose and Spotiflow environment active, you can choose writable
cache paths. Set these variables before starting pyHiM or launching Jupyter.
If you leave them unset, both packages use their default caches under your home
directory.

```bash
export CELLPOSE_LOCAL_MODELS_PATH="$HOME/.cache/pyhim-cellpose/models"
export SPOTIFLOW_CACHE_DIR="$HOME/.cache/pyhim-spotiflow"
mkdir -p "$CELLPOSE_LOCAL_MODELS_PATH" "$SPOTIFLOW_CACHE_DIR"
```

To keep these settings for new terminals, add the two `export` lines to `~/.bashrc` for Bash or `~/.zshrc` for Zsh. Open a new terminal or source the file afterward. For batch jobs, add the exports to the job script. Restart notebook kernels after changing their environment.

Download and load the models you plan to use. This example fetches both Cellpose
models. Remove a name from the list if you only need one.

```bash
# Cellpose
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=-1 python - <<'PYCODE'
from cellpose import models
for name in ("nuclei", "cyto3"):
    model = models.CellposeModel(gpu=False, model_type=name)
    print(name, model.pretrained_model)
PYCODE

# Spotiflow
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=-1 python - <<'PYCODE'
from spotiflow.model import Spotiflow
Spotiflow.from_pretrained("smfish_3d", map_location="cpu")
print("Spotiflow smfish_3d loaded")
PYCODE
```

The same cached weights work on CPU and GPU. Spotiflow's `map_location="cpu"`
and Cellpose's `gpu=False` let you load and check the models on CPU during
download. For GPU inference, activate your CUDA environment, keep the same cache
paths, and set `cellpose.device` or `spotiflow.device` to `"cuda"` in
`parameters.json`. To switch Cellpose models, set `cellpose.model_type` to
`"nuclei"` or `"cyto3"`.

See the [Cellpose](tutorials/cellpose.md) and [Spotiflow](tutorials/spotiflow.md) tutorials for complete `parameters.json` settings and run instructions.
