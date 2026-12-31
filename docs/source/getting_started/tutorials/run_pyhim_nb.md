# Tutorial for pyHiM notebook

A Jupyter notebook combines explanatory text, executable code and its outputs.
Create a dedicated environment for this tutorial to keep Jupyter and its
dependencies separate from your regular pyHiM installation.

## Create a tutorial environment

Install [Git and uv](../quick_install.md) first. On Linux x86_64, open a
terminal in the pyHiM repository and run:

```bash
uv python install 3.11
uv venv --python 3.11 .venv-tutorial
env -u PYTHONPATH uv pip install --python .venv-tutorial/bin/python \
  --index-strategy unsafe-best-match \
  -r environments/py311-cellpose3-spotiflow-cpu.txt -e .
env -u PYTHONPATH uv pip install --python .venv-tutorial/bin/python \
  -c environments/py311-cellpose3-spotiflow-cpu.txt jupyterlab ipykernel "ipython==8.18.1"
env -u PYTHONPATH uv pip check --python .venv-tutorial/bin/python
```

This creates `.venv-tutorial` with the CPU environment, Cellpose, Spotiflow and Jupyter. Choose a new environment name if `.venv-tutorial` already exists. The environment uses the source in this checkout, so switching branches also changes the code used by the tutorial.

Activate it and register the kernel:

```bash
source .venv-tutorial/bin/activate
env -u PYTHONPATH python -m ipykernel install --user --name pyhim-tutorial-py311 \
  --display-name "pyHiM tutorial (Python 3.11)"
env -u PYTHONPATH jupyter lab
```

The kernel is registered for your user account; choose a different `--name` if
that name is already in use. Start Jupyter without an old `PYTHONPATH`, which
could otherwise cause imports from another checkout. The `--user` command writes
a Jupyter kernelspec; the package environment stays in `.venv-tutorial`.

## Open and run the tutorial

1. Open the notebook and its helper from your checkout, under
   `docs/source/getting_started/tutorials/notebooks/`, or download the
   {download}`notebook <notebooks/full_pyHiM_run.ipynb>` and
   {download}`plotting helper <notebooks/jupyter_functions_plots.py>` from this
   documentation version. Keep both in the same folder.
2. In JupyterLab open `full_pyHiM_run.ipynb` and select **pyHiM tutorial
   (Python 3.11)** from the Kernel menu.
3. Follow the notebook's dataset and parameters instructions, then run each
   cell with the Run button or `Shift+Enter`.

![select_kernel_screenshot](../../_static/select_kernel.png)

![run_notebook_screenshot](../../_static/run_notebook.png)
