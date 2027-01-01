#!/usr/bin/env bash
# Install Python 3.11 without replacing any existing environment.
set -euo pipefail

usage() {
    echo "Usage: bash install_pyhim_standard_uv.sh [ENVIRONMENT_PATH]"
    echo "Default: .venv in this checkout; relative paths are relative to this checkout."
    echo "The destination must not exist. Requires Git and uv."
}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    usage
    exit 0
fi
if (( $# > 1 )); then
    usage >&2
    exit 2
fi
PYHIM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PYHIM_DIR"
ENV_DIR="${1:-.venv}"
[[ "$ENV_DIR" = /* ]] || ENV_DIR="$PYHIM_DIR/$ENV_DIR"

# Refuse before invoking uv, including compatible environments and dangling links.
if [[ -e "$ENV_DIR" || -L "$ENV_DIR" ]]; then
    echo "Destination already exists: $ENV_DIR" >&2
    if [[ -x "$ENV_DIR/bin/python" ]]; then
        if ! env -u PYTHONPATH "$ENV_DIR/bin/python" -c \
            'import sys; sys.exit(sys.version_info[:2] != (3, 11))'; then
            echo "Its interpreter is incompatible; this installer requires Python 3.11." >&2
        fi
    fi
    echo "Nothing changed. Choose a new path: bash install_pyhim_standard_uv.sh .venv-py311-new" >&2
    exit 1
fi
for prerequisite in git uv; do
    if ! command -v "$prerequisite" >/dev/null 2>&1; then
        echo "Missing $prerequisite. See docs/source/getting_started/quick_install.md." >&2
        exit 1
    fi
done

env -u PYTHONPATH uv python install 3.11
env -u PYTHONPATH uv venv --python 3.11 "$ENV_DIR"
PYTHON="$ENV_DIR/bin/python"
env -u PYTHONPATH uv pip install --python "$PYTHON" -r environments/requirements-py311-resolved.txt
env -u PYTHONPATH uv pip check --python "$PYTHON"
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg "$PYTHON" -c \
    'import numpy, scipy, astropy, bigfish, traceratops, pyHiM; from stardist.models import StarDist3D; from apifish.image import projection; print("Imports OK:", pyHiM.__file__, projection.__file__)'
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg "$ENV_DIR/bin/pyhim" --help
printf '\nInstallation complete. Activate with:\nsource %q\n' "$ENV_DIR/bin/activate"
echo "Run with: env -u PYTHONPATH pyhim --help"
echo "See docs/source/getting_started/quick_install.md for the test dataset and suite."
