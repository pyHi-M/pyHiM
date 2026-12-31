#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
docs_env="${1:-.venv-docs}"
if [[ "${docs_env}" != /* ]]; then
    docs_env="${repo_dir}/${docs_env}"
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "uv is required. Install it from https://docs.astral.sh/uv/getting-started/installation/" >&2
    exit 2
fi
if ! command -v pandoc >/dev/null 2>&1; then
    echo "Pandoc is required by the notebook documentation. Install Pandoc and rerun." >&2
    exit 2
fi

if [[ -e "${docs_env}" || -L "${docs_env}" ]]; then
    if [[ ! -x "${docs_env}/bin/python" ]]; then
        echo "Existing documentation environment has no Python: ${docs_env}" >&2
        echo "Choose a new path or inspect the existing directory." >&2
        exit 2
    fi
    if ! "${docs_env}/bin/python" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 11) else 1)'; then
        echo "Existing documentation environment is not Python 3.11: ${docs_env}" >&2
        echo "Choose a new destination; this script does not replace environments." >&2
        exit 2
    fi
else
    uv python install 3.11
    uv venv --python 3.11 "${docs_env}"
fi

cd "${repo_dir}"
env -u PYTHONPATH uv pip install --python "${docs_env}/bin/python" \
    -r docs/requirements.txt
env -u PYTHONPATH uv pip install --python "${docs_env}/bin/python" \
    --no-deps -e "${repo_dir}"

mkdir -p "${repo_dir}/docs/build"
export MPLBACKEND=Agg
export MPLCONFIGDIR="${repo_dir}/docs/build/.matplotlib"
"${docs_env}/bin/sphinx-build" -n -W --keep-going -b html \
    docs/source docs/build/html

echo "Documentation built at: ${repo_dir}/docs/build/html/index.html"
echo "Python environment: ${docs_env}"
