# Python 3.11 installation with uv

This is the canonical source-installation workflow. Before the Python 3.11
migration merges, select `development-python3.11`; after it merges into
`development`, select `development` instead. The environment steps stay the same.
These instructions do not announce a new PyPI release.

The validated platform is Debian GNU/Linux 13, x86_64, CPU execution. Windows,
macOS and GPU compatibility are not established by this workflow. Automated tests
are separate from the maintainer's full pipeline validation before merging into
`development`. See the [dependency investigation](../contributor/dependency_upgrade.md).

## Prerequisites

Use a Bash terminal on Linux. Install [Git](https://git-scm.com/downloads) and
[uv](https://docs.astral.sh/uv/getting-started/installation/) using their platform
instructions. Reopen your terminal if necessary, then run:

```bash
git --version
uv --version
uv python install 3.11
```

uv downloads Python 3.11 without replacing system Python or Python 3.9. Allow
network access and disk space for Python, Git sources, TensorFlow and the scientific
packages. No permanent `PATH` or `PYTHONPATH` additions are needed: activate the
environment and use the installed `pyhim` entry point. Legacy `PYTHONPATH` entries
can import another pyHiM or apiFISH checkout; commands below clear that variable
only for that command using `env -u PYTHONPATH`. Review obsolete shell startup
entries separately.

## Install from scratch

Choose a new checkout directory and unused environment path:

```bash
git clone --branch development-python3.11 https://github.com/pyHi-M/pyHiM.git pyHiM-py311
cd pyHiM-py311
uv venv --python 3.11 .venv
# Stay in the repository root: the requirements file contains -e .
env -u PYTHONPATH uv pip install --python .venv/bin/python -r requirements-py311-resolved.txt
```

Alternatively, after cloning, run `bash install_pyhim_uv.sh` **instead of** the
`uv venv` and `uv pip install` commands. It downloads Python 3.11, creates `.venv`,
installs the recorded requirements and runs dependency/import/CLI checks. An
explicit destination is supported:

```bash
bash install_pyhim_uv.sh .venv-py311
```

Relative paths are relative to the script's checkout, even if invoked elsewhere;
absolute destinations also work. The installer refuses every existing destination,
including compatible environments, files and dangling symlinks. It never deletes
or replaces an environment. A failed partial installation is retained for
inspection: choose another unused path to retry. The installer does not initialize
the test dataset or run the suite.

## Verify and test

From the repository root, for the `.venv` environment above:

```bash
env -u PYTHONPATH uv pip check --python .venv/bin/python
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg .venv/bin/python -c \
  'import sys, numpy, scipy, astropy, bigfish, traceratops, pyHiM; from stardist.models import StarDist3D; from apifish.image import projection; print(sys.executable, sys.version); print(pyHiM.__file__, projection.__file__)'
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg .venv/bin/pyhim --help
# Required for tests: this is a Git submodule, not a symlink.
git submodule update --init --recursive
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg \
  .venv/bin/python -m pytest tests/ -vv
```

`CUDA_VISIBLE_DEVICES=-1` selects CPU execution and `MPLBACKEND=Agg` avoids a
plotting display. Run interactively after installation with:

```bash
source .venv/bin/activate
env -u PYTHONPATH pyhim --help
deactivate
```

## Keep Python 3.9 and 3.11 operational alongside each other

Prefer separate sibling checkouts as well as separate environments. Suppose your
existing installation is `~/Repositories/pyHiM` with its own `.venv`. Leave that
checkout and environment untouched. Follow the fresh-install commands from
`~/Repositories` to create the sibling `~/Repositories/pyHiM-py311` and its own
Python 3.11 `.venv`. Do not switch branches or run the installer in the original
checkout. In a fresh terminal, select and identify the original installation:

```bash
cd ~/Repositories/pyHiM
source .venv/bin/activate
env -u PYTHONPATH python -c 'import sys, pyHiM; print(sys.executable, sys.version); print(pyHiM.__file__)'
command -v pyhim
deactivate
```

Select and identify the new installation:

```bash
cd ~/Repositories/pyHiM-py311
source .venv/bin/activate
env -u PYTHONPATH python -c 'import sys, pyHiM; print(sys.executable, sys.version); print(pyHiM.__file__)'
command -v pyhim
env -u PYTHONPATH pyhim --help
deactivate
```

An editable installation (`-e .`) imports source from its checkout. If two
environments point to one editable checkout, switching its branch or editing its
files changes what **both** environments import. Environments isolate packages;
separate checkouts also isolate the editable source.

## Migrate an existing checkout

Pulling code does **not** upgrade an existing virtual environment. Inspect
`git status` and your branch and preserve local work before switching to
`development-python3.11`, or switching/pulling `development` after the merge.
Do not force-switch or discard local changes. Once the checkout contains the
migration code, create a distinct environment from its repository root:

```bash
# Preserve .venv; choose an unused destination.
uv python install 3.11
uv venv --python 3.11 .venv-py311
env -u PYTHONPATH uv pip install --python .venv-py311/bin/python -r requirements-py311-resolved.txt
env -u PYTHONPATH uv pip check --python .venv-py311/bin/python
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg .venv-py311/bin/python -c \
  'import sys, numpy, scipy, astropy, bigfish, traceratops, pyHiM; from stardist.models import StarDist3D; from apifish.image import projection; print(sys.executable, sys.version); print(pyHiM.__file__, projection.__file__)'
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg .venv-py311/bin/pyhim --help
git submodule update --init --recursive
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg \
  .venv-py311/bin/python -m pytest tests/ -vv
source .venv-py311/bin/activate
```

The installer alternative is `bash install_pyhim_uv.sh .venv-py311` before creating
that destination. Explicit interpreter paths above target the new environment even
if the old one is active. Preserving `.venv` alone does not preserve old editable
source behavior after a branch switch: use the sibling checkout workflow when
both versions must remain operational.

## Dependency files and Python support

`uv pip install -r requirements-py311-resolved.txt` installs the recorded package
selection, including editable pyHiM and unchanged Big-FISH 0.6.2. The scientific
constraints are in `constraints-py311.txt`. The recorded file is **not a fully
immutable lockfile**: traceratops follows moving `dev` and pyHiM is editable.

The apiFISH revision is pinned to the validated Python 3.11 commit. Its upstream
branch named `python-3.11` has since changed to require Python 3.13 and NumPy 2;
following its head now breaks this installation. A bare editable install cannot
supply the compatible Git source. See [Developer installation](../contributor/dev_installation.md)
for constrained resolution and deliberate Git dependency updates.

`pyproject.toml` still declares Python `>=3.9` and retains legacy scientific bounds
below 3.11. The selected apiFISH revision requires `>=3.11,<3.12` and traceratops
requires `>=3.11`, so this environment is narrower than that metadata declaration.
Python 3.9 support was not removed; it needs separate validation. The pre-commit
workflow also still uses Python 3.9. The [stable installation guide](https://pyhim.readthedocs.io/en/stable/getting_started/quick_install.html)
contains historical Python 3.9/conda instructions for older releases.
