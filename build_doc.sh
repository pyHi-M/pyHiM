#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

docs_python=.venv-docs/bin/python
if [[ ! -x "$docs_python" ]]; then
    echo "Create .venv-docs first. See docs/source/contributor/build_doc.md." >&2
    exit 2
fi
if ! command -v pandoc >/dev/null 2>&1; then
    echo "Install Pandoc to render the notebook pages." >&2
    exit 2
fi

env -u PYTHONPATH MPLBACKEND=Agg "$docs_python" -m sphinx \
    -n -W --keep-going -b html docs/source docs/build/html
