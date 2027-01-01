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

For documentation setup, see [Build locally](build_doc.md#build-locally).
