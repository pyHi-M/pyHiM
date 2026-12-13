# Installation

|OS|Linux|Windows|Mac|
|:-:|:-:|:-:|:-:|
|**compatibility**|Yes|Yes|Yes|

## Install conda

*We use conda environment to avoid version problem between pyHiM dependencies and other applications.*

We recommend to download the lighter version `miniconda` if you only intend to use pyHiM without developing new applications.

- [Installing conda on Linux](https://conda.io/projects/conda/en/stable/user-guide/install/linux.html)
- [Installing conda on Windows](https://conda.io/projects/conda/en/stable/user-guide/install/windows.html)
- [Installing conda on macOS](https://docs.conda.io/projects/conda/en/stable/user-guide/install/macos.html)

## Create conda environment

Open a **terminal** (for Windows user: from the Start menu, open the **Anaconda Prompt**). Create a conda environment and activate it:
```
conda create -n pyHiM python=3.9
conda activate pyHiM
```

## Install pyHiM

```{warning}
To use the latest version (development), please follow the [developer installation](../contributor/dev_installation.md).
```

```bash
pip install pyhim
```

```{note}
To check if pyHiM is well installed, run:
`pyhim --help`
```


## Optional Cellpose 3 environment and model cache

The integrated Cellpose `mask_3d` backend requires the
[experimental Python 3.11 environment](../contributor/cellpose3_spotiflow_environment.md).
Use its installer alongside your working installation. The regular installation
above does not provide this validated environment.

For this backend, we recommend the following persistent environment variable
so model downloads use one writable cache across terminal sessions. Add this
line **once** to `~/.bashrc` for Bash, or `~/.zshrc` for Zsh:

```bash
export CELLPOSE_LOCAL_MODELS_PATH="$HOME/.cache/pyhim-cellpose/models"
```

Open a new terminal, or load the appropriate file into your current shell:

```bash
source ~/.bashrc  # Zsh: source ~/.zshrc
mkdir -p "$CELLPOSE_LOCAL_MODELS_PATH"
printf '%s\n' "$CELLPOSE_LOCAL_MODELS_PATH"
```

Set the variable before starting Python, pyHiM, or a notebook kernel. For
batch jobs or services that do not read interactive shell startup files,
include the same export in the job script or service environment. The installer
does not modify shell startup files automatically.

Weights are **not installed with the Python package**. With the experimental
Cellpose environment activated, download the `nuclei` model for the first time:

```bash
source "$HOME/.venvs/pyhim311-cellpose3-spotiflow/bin/activate"
python - <<'PYCODE'
from cellpose import models
model = models.CellposeModel(gpu=False, model_type="nuclei")
print("Cached weights:", model.pretrained_model)
PYCODE
```

This requires network access to `https://www.cellpose.org/models`; later runs
reuse the cached file. Without the variable, Cellpose uses `~/.cellpose/models`.
If you already downloaded weights there, you may keep that cache by setting
`CELLPOSE_LOCAL_MODELS_PATH="$HOME/.cellpose/models"` instead. For offline use,
transfer a compatible weights file and set `cellpose.pretrained_model` to its
absolute path in `parameters.json`.

Continue with [Cellpose configuration and execution](tutorials/cellpose.md).
