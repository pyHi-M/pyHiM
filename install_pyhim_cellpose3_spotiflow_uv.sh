#!/usr/bin/env bash
# Install into a NEW environment, alongside an existing pyHiM installation.
set -euo pipefail

if [[ $# -gt 2 ]]; then
    echo "Usage: $0 [new-environment-path] [cpu|cu118|cu128]" >&2
    exit 2
fi

PYHIM_BACKEND="${2:-cpu}"
if [[ "$PYHIM_BACKEND" != cpu && "$PYHIM_BACKEND" != cu118 && "$PYHIM_BACKEND" != cu128 ]]; then
    echo "Backend must be cpu, cu118 or cu128" >&2
    exit 2
fi

PYHIM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYHIM_TEST_ENV="${1:-${HOME}/.venvs/pyhim311-cellpose3-spotiflow}"
if [[ "${PYHIM_TEST_ENV}" != /* ]]; then
    PYHIM_TEST_ENV="${PWD}/${PYHIM_TEST_ENV}"
fi

if [[ -e "${PYHIM_TEST_ENV}" || -L "${PYHIM_TEST_ENV}" ]]; then
    echo "Refusing to overwrite existing path: ${PYHIM_TEST_ENV}" >&2
    echo "Choose a new environment path; your working pyHiM environment is unchanged." >&2
    exit 2
fi
if ! command -v uv >/dev/null 2>&1; then
    echo "Install uv first: https://docs.astral.sh/uv/getting-started/installation/" >&2
    exit 2
fi

# Use explicit paths, even when called with another environment already active.
# PYTHONPATH/PYTHONHOME from a working installation must not shadow this checkout.
unset PYTHONPATH PYTHONHOME
cd "${PYHIM_DIR}"
uv venv --python 3.11 "${PYHIM_TEST_ENV}"
uv pip install --python "${PYHIM_TEST_ENV}/bin/python" \
    --index-strategy unsafe-best-match \
    -r "environments/py311-cellpose3-spotiflow-${PYHIM_BACKEND}.txt" -e "${PYHIM_DIR}"
uv pip check --python "${PYHIM_TEST_ENV}/bin/python"

CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg "${PYHIM_TEST_ENV}/bin/python" - <<'PY'
from importlib.metadata import version

from cellpose import models  # noqa: F401
from spotiflow.model import Spotiflow  # noqa: F401
from stardist.models import StarDist2D, StarDist3D  # noqa: F401

for name in ("pyhim", "cellpose", "spotiflow", "torch", "tensorflow"):
    print(f"{name}: {version(name)}")
PY

echo ""
echo "Installed in: ${PYHIM_TEST_ENV}"
echo "Activate with: source \"${PYHIM_TEST_ENV}/bin/activate\""
echo "Test from ${PYHIM_DIR}:"
echo "git submodule update --init --recursive"
echo "env -u PYTHONPATH CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg python -m pytest tests/ -q"
