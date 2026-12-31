# Developer installation

Follow the [installation guide](../getting_started/quick_install.md) to create the default environment.

## Contributor tools

Install pre-commit into your chosen development environment and activate it before:

```bash
pre-commit install
pre-commit run --all-files
```

## Build documentation locally

Use the [documentation build](build_doc.md#build-locally)
from the repository root:

```bash
bash build_doc.sh
```

Use a separate Python 3.9 environment for the documentation dependencies and install Pandoc.
