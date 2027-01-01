# Installation

|OS|Linux|Windows|Mac|
|:-:|:-:|:-:|:-:|
|**compatibility**|Yes|Yes|Yes|


The following instructions use [Git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/getting-started/installation/) to install pyHiM from the development branch and setup the environment.

## Install using the pyHiM repository

Use git to clone the pyHiM repository locally:

```bash
export REPOSITORIES="$HOME/Repositories"
mkdir -p $REPOSITORIES

export PYHIM="$REPOSITORIES/pyHiM"
mkdir -p $PYHIM
git clone --branch development https://github.com/pyHi-M/pyHiM.git
```

Setup environment variables by editing your $HOME/.bashrc. In a terminal, use nano as follows:

```bash
nano $HOME/.bashrc
```

Add the following lines to the end so that you don't need to set these up everytime you run pyHiM:

```sh
export PATH="$PATH:$PYHIM/src"
export PATH="$PATH:$PYHIM/src/toolbox/file_handling"
export PATH="$PATH:$PYHIM/src/postProcessing"
export PYTHONPATH="$PYTHONPATH:$PYHIM/src"
export MPLBACKEND=agg
```

## Create environement

### CPU environments

Use uv to create an environment that runs pyHiM using only the CPU:

```bash
bash install_pyhim_standard_uv.sh .venv
source .venv/bin/activate
```

### GPU environments

If you want to use an NVIDIA GPU (e.g. for Stardist, Cellpose or Spotiflow), install the environment as follows:

```bash
bash install_pyhim_uv.sh .venv-gpu cu128
# Alternative for older GPUs: bash install_pyhim_uv.sh .venv-gpu cu118
source .venv-gpu/bin/activate
```

You can also give the installer different, unused environment names, for example `bash install_pyhim_uv.sh .venv-pyhim`. With this procedure, existing environemnts will not be overwriten.

More instructions on setting up CUDA-compatible environments can be found in [Environment](../contributor/dev_env.md). 

### Environment without cellpose/ spotiflow support

For a CPU environment without Cellpose or Spotiflow, run the following from the repository root instead:

```bash
env -u PYTHONPATH uv pip check --python .venv/bin/python
```

## Environment for Python 3.9 (older versions of pyHiM)

To use pyHiM versions with Python 3.9:

```bash
uv python install 3.9
uv venv --python 3.9 .venv-py39
env -u PYTHONPATH uv pip install --python .venv-py39/bin/python \
  -e . 'numpy==1.26.4' 'tensorflow==2.19.0' \
  'traceratops @ git+https://github.com/pyHi-M/traceratops.git@v1.0.1'
env -u PYTHONPATH uv pip check --python .venv-py39/bin/python
```

The two checkouts can share a parent folder. Activate the environment belonging to the version you want to run. Separate checkouts keep both versions available at the same time: an editable environment uses the source in its checkout, so switching branches in a shared checkout changes the code seen by both environments. Do not run the old `master` installer over an existing `.venv`; it deletes that directory.

### Checking installation

To check the installation and run the test suite, use the installed environment from the repository root:

```bash
# verify pyHiM can be invoked
source .venv/bin/activate
env -u PYTHONPATH pyhim --help

# install the test dataset
git submodule update --init --recursive

# run the unit tests
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg .venv/bin/python -m pytest tests/ -q
```

Replace `.venv` with your environment path if you chose another one. The submodule contains the test dataset. `env -u PYTHONPATH` prevents an older checkout in `PYTHONPATH` from overriding the installed code.

## Downloading and configuring AI models

### StarDist models

pyHiM includes its trained StarDist models in `src/stardist_models`. The default models are selected automatically for mask segmentation and spot localization, so no additional download or environment variable is needed. To check the files, run `ls src/stardist_models` from the repository root. See [StarDist models](tutorials/stardist.md) to use your own trained model.

### Cellpose and Spotiflow models

Activate your pyHiM environment and choose writable model directories before starting pyHiM or a notebook:

```bash
source .venv/bin/activate
export CELLPOSE_LOCAL_MODELS_PATH="$HOME/.cache/pyhim-cellpose/models"
export SPOTIFLOW_CACHE_DIR="$HOME/.cache/pyhim-spotiflow"
mkdir -p "$CELLPOSE_LOCAL_MODELS_PATH" "$SPOTIFLOW_CACHE_DIR"
```

To keep these settings for new terminals, add the two `export` lines to `~/.bashrc` for Bash or `~/.zshrc` for Zsh. Open a new terminal or source the file afterward. For batch jobs, add the exports to the job script. Restart notebook kernels after changing their environment.

Download and check the default Cellpose and Spotiflow models with:

```bash
# Cellpose
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=-1 python - <<'PYCODE'
from cellpose import models
model = models.CellposeModel(gpu=False, model_type="nuclei")
print("Cellpose weights:", model.pretrained_model)
PYCODE

# Spotiflow
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=-1 python - <<'PYCODE'
from spotiflow.model import Spotiflow
Spotiflow.from_pretrained("smfish_3d", map_location="cpu")
print("Spotiflow smfish_3d loaded")
PYCODE
```

See the [Cellpose](tutorials/cellpose.md) and [Spotiflow](tutorials/spotiflow.md) tutorials for complete `parameters.json` settings and run instructions.
