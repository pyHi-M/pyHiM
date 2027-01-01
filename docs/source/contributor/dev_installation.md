# Developer installation

Clone pyHiM and create an environment using the
[installation guide](../getting_started/quick_install.md). Activate that
environment and run the commands below from the repository root. The installer
uses an editable installation, so Python source changes are picked up when you
run pyHiM again.

## Set up pre-commit

```bash
uv pip install --python "$(command -v python)" pre-commit
pre-commit --version
pre-commit install
pre-commit run --all-files
```

`pre-commit install` enables the checks for future commits in this checkout.
Run `pre-commit run --all-files` to check your changes before committing.

## Build documentation locally

Use a separate documentation environment. Install Pandoc and follow the
[local documentation build instructions](build_doc.md#build-locally). Open
`docs/build/html/index.html` to inspect the result.
