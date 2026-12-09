#!/usr/bin/env bash
set -euo pipefail

# -----------------------------
# User settings
# -----------------------------

PYHIM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname -- "${PYHIM_DIR}")"
PYTHON_VERSION="3.9"

# -----------------------------
# Install uv if missing
# -----------------------------

if ! command -v uv >/dev/null 2>&1; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="${HOME}/.local/bin:${PATH}"
else
    echo "uv already installed."
fi

# -----------------------------
# Create fresh uv environment
# -----------------------------

cd "${PYHIM_DIR}"

if [ -d ".venv" ]; then
    echo "Removing existing .venv..."
    rm -rf .venv
fi

uv venv .venv --python "${PYTHON_VERSION}"
source .venv/bin/activate

# -----------------------------
# Install pinned scientific stack
# -----------------------------

uv pip install --upgrade pip wheel
uv pip install "setuptools<70"

uv pip install \
    "numpy==1.26.4" \
    "scipy==1.13.1" \
    "astropy==6.0.1" \
    "photutils==1.11.0" \
    "scikit-image==0.19.2" \
    "scikit-learn==1.6.1" \
    "pandas==2.2.3" \
    "dask==2024.8.0" \
    "distributed==2024.8.0" \
    "numba==0.60.0" \
    "tifffile==2024.8.30" \
    "pillow==11.1.0" \
    "matplotlib" \
    "pytest==8.4.2"

uv pip install \
    "csbdeep==0.8.1" \
    "stardist==0.9.1" \
    "tensorflow==2.19.0" \
    "tensorflow-addons==0.23.0" \
    "tensorflow-io-gcs-filesystem==0.37.1"

uv pip install \
    "roipoly==0.5.3" \
    "rich==13.9.4" \
    "requests==2.32.4" \
    "pyyaml==6.0.2" \
    "tqdm==4.67.1" \
    "cloudpickle==3.1.1" \
    "pympler==1.1" \
    "dataclasses-json==0.6.7"

# -----------------------------
# Install traceratops and pyHiM
# -----------------------------

# traceratops 2.0 requires Python 3.11 or newer.
uv pip install "traceratops @ git+https://github.com/pyHi-M/traceratops.git@v1.0.1" -e "${PYHIM_DIR}"

# -----------------------------
# Clone apiFISH
# -----------------------------

cd "${REPO_DIR}"

if [ ! -d "apiFISH" ]; then
    git clone https://github.com/apiFISH/apiFISH.git
else
    echo "apiFISH repository already exists."
fi

cd "${REPO_DIR}/apiFISH"
git checkout development

# -----------------------------
# Optional PATH/PYTHONPATH setup
# -----------------------------

echo ""
echo "Add this to your ~/.bashrc if pyHiM.py is not found:"
echo ""
echo "export PATH=\"\$PATH:${PYHIM_DIR}/src\""
echo "export PATH=\"\$PATH:${PYHIM_DIR}/src/toolbox/file_handling\""
echo "export PATH=\"\$PATH:${PYHIM_DIR}/src/postProcessing\""
echo "export PYTHONPATH=\"\$PYTHONPATH:${PYHIM_DIR}/src\""
echo "export PYTHONPATH=\"\$PYTHONPATH:${REPO_DIR}/apiFISH\""
echo "export MPLBACKEND=agg"
echo ""

# -----------------------------
# Test installation
# -----------------------------

python -c "import numpy, scipy, astropy; print('numpy', numpy.__version__); print('scipy', scipy.__version__); print('astropy', astropy.__version__)"
python -c "import traceratops; print('traceratops OK')"
python -c "import pkg_resources; print('pkg_resources OK')"

echo ""
echo "Installation complete."
echo "Activate with:"
echo "source \"${PYHIM_DIR}/.venv/bin/activate\""
echo ""
echo "Test pyHiM with:"
echo "python \"${PYHIM_DIR}/src/pyHiM.py\" --help"
