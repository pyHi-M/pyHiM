# Installation

Install pyHiM with [Git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/getting-started/installation/). The default environment uses Python 3.11 and includes StarDist, Cellpose 3 and Spotiflow. These instructions target Linux x86_64.

## Install pyHiM

In a terminal, run:

```bash
git clone --branch development https://github.com/pyHi-M/pyHiM.git
cd pyHiM
uv python install 3.11
bash install_pyhim_uv.sh
source .venv/bin/activate
env -u PYTHONPATH pyhim --help
```

The installer creates `.venv` for CPU processing. To use an NVIDIA GPU with Cellpose or Spotiflow, choose a CUDA environment as described in [Environment](../contributor/dev_env.md). You can also give the installer a different, unused environment path, for example `bash install_pyhim_uv.sh .venv-pyhim`. It will not overwrite an existing path.

For a CPU environment without Cellpose or Spotiflow, run the following from the repository root instead:

```bash
bash install_pyhim_standard_uv.sh .venv-standard
source .venv-standard/bin/activate
```

To check the installation and run the test suite, use the installed environment from the repository root:

```bash
env -u PYTHONPATH uv pip check --python .venv/bin/python
git submodule update --init --recursive
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg .venv/bin/python -m pytest tests/ -q
```

Replace `.venv` with your environment path if you chose another one. The submodule contains the test dataset. `env -u PYTHONPATH` prevents an older checkout in `PYTHONPATH` from overriding the installed code.

## Install an older version with Python 3.9

To use a Python 3.9 version of pyHiM, install the older `master` branch in its own checkout and environment:

```bash
git clone --branch master https://github.com/pyHi-M/pyHiM.git pyHiM-py39
cd pyHiM-py39
uv python install 3.9
uv venv --python 3.9 .venv-py39
env -u PYTHONPATH uv pip install --python .venv-py39/bin/python \
  -e . 'numpy==1.26.4' 'tensorflow==2.19.0' \
  'traceratops @ git+https://github.com/pyHi-M/traceratops.git@v1.0.1'
env -u PYTHONPATH uv pip check --python .venv-py39/bin/python
source .venv-py39/bin/activate
env -u PYTHONPATH pyhim --help
```

The two checkouts can share a parent folder. Activate the environment belonging to the version you want to run. Separate checkouts keep both versions available at the same time: an editable environment uses the source in its checkout, so switching branches in a shared checkout changes the code seen by both environments. Do not run the old `master` installer over an existing `.venv`; it deletes that directory.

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

The downloads require network access. For offline use, transfer a compatible Cellpose 3 weights file and set `cellpose.pretrained_model` to its absolute path; for Spotiflow transfer the complete model folder and set `spotiflow.model_path`. See the [Cellpose](tutorials/cellpose.md) and [Spotiflow](tutorials/spotiflow.md) tutorials for complete `parameters.json` settings and run instructions.
