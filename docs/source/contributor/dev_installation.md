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

Run these commands from the repository root and open `docs/build/html/index.html`
to inspect the result. CI and Read the Docs use the same pinned requirements.

## Step to setup pre-commit in local
- environment installation
  `pip install pre-commit`

- check if it's well installed
  `pre-commit --version`

- install command of the file ".pre-commit-config.yaml" inside ".git/hooks/pre-commit"
  `pre-commit install`

- fix strange issue or warning
  `pre-commit autoupdate --repo https://github.com/pre-commit/pre-commit-hooks`

- test pre-commit without any commit
  `pre-commit run --all-files`

- Update pre-commit file
  - `pre-commit clean`
  - `pre-commit autoupdate`
  - `pre-commit install`