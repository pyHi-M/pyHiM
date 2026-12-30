#!/bin/bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# Run from a Python 3.9 environment with docs/requirements.txt and Pandoc installed.
export MPLBACKEND=Agg
sphinx-build -n -W --keep-going -b html docs/source docs/build/html
