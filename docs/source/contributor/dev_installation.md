# Developer installation

Use the canonical [Python 3.11 installation guide](../getting_started/quick_install.md)
for prerequisites, fresh installs, parallel Python 3.9/3.11 checkouts, migration,
activation, import/CLI checks and headless tests with the dataset submodule.
The [dependency upgrade investigation](dependency_upgrade.md) explains the newer
scientific packages and the experimental Astropy 8/NumPy 2 environment.

## Recorded selection versus development resolution

To install the recorded package selection, create a new Python 3.11 environment
and run from the repository root (the file contains `-e .`):

```bash
env -u PYTHONPATH uv pip install --python .venv/bin/python -r requirements-py311-resolved.txt
```

For a **new development resolution**, use another unused environment with the
scientific constraints and explicit Git sources:

```bash
uv python install 3.11
uv venv --python 3.11 .venv-py311-dev
env -u PYTHONPATH uv pip install --python .venv-py311-dev/bin/python \
  -c constraints-py311.txt -e . pytest tensorflow tensorflow-addons 'big-fish==0.6.2' \
  'apifish @ git+https://github.com/apiFISH/apiFISH.git@32cd55c1b87622a7e0306cdf025bfb87f8318fea' \
  'traceratops @ git+https://github.com/pyHi-M/traceratops.git@dev'
env -u PYTHONPATH uv pip check --python .venv-py311-dev/bin/python
```

Constraints bound versions; they do not install packages or supply Git sources.
This resolution can differ from the recorded selection and requires validation.
apiFISH's branch named `python-3.11` now requires Python 3.13, so the Python 3.11
commands deliberately retain the compatible commit. traceratops follows moving
`dev`; the requirements file is not a fully immutable lockfile. Big-FISH remains
0.6.2. apiFISH metadata identifies the selected source as 0.8.0; use the explicit
Git requirement rather than assuming a matching PyPI release is available.

A bare `uv pip install -e .` uses project metadata, which does not encode the full
migration environment or its compatible Git sources. `uv sync` does not
automatically consume these requirements or constraints files.

## Deliberately update branch dependencies

Existing installations do not track Git branch changes automatically. To refresh
traceratops intentionally:

```bash
env -u PYTHONPATH uv pip install --python .venv-py311-dev/bin/python \
  -c constraints-py311.txt --upgrade-package traceratops \
  'traceratops @ git+https://github.com/pyHi-M/traceratops.git@dev'
```

For apiFISH, inspect the proposed revision's Python and scientific requirements
first, then replace the pinned commit explicitly in a new environment. Do not
substitute the current `python-3.11` branch head. Record tested versions/commits
when updating dependency files. Repeat dependency/import/CLI checks and the full
headless suite from the canonical guide with the selected environment's explicit
interpreter. Initialize `pyhim-small-dataset` with
`git submodule update --init --recursive`; never replace it with a symlink.
The maintainer must still validate a full pipeline before merging into
`development`.

When developing apiFISH locally, provide its editable checkout explicitly and
retain the constraints. The separate [Working with apiFISH](work_with_apifish.md)
page describes upstream Big-FISH cherry-picks, not environment installation.
Older Python 3.9/conda installation instructions in stable docs are historical.

## Contributor tools

Install pre-commit into your chosen development environment and activate it before:

```bash
pre-commit install
pre-commit run --all-files
```

## Build documentation locally

Use the [canonical uv-based documentation build](build_doc.md#local-python-311-build)
from the repository root:

```bash
bash build_doc.sh
```

The script provisions or reuses a Python 3.11 docs environment and uses the
committed `docs/requirements.txt` resolution. Install Pandoc separately before
the first build. Do not install docs dependencies into or change the packages
of your analysis environment.

## Cellpose 3 / Spotiflow environments

Use the [separate environment instructions](cellpose3_spotiflow_environment.md)
for this branch's tested optional backends. They preserve an existing working
installation and include test commands. For device selection and CUDA variants,
see [CPU and NVIDIA GPU environments](nvidia_gpu_environment.md).
