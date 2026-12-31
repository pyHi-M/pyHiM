# Tutorial for pyHiM notebook

A Jupyter notebook combines explanatory text, executable code and its outputs.
The following instructions create a dedicated Python 3.11 tutorial environment,
separate from the one used for routine pyHiM runs.

## Create a tutorial environment

Install [Git and uv](../quick_install.md) first. From the root of your Python 3.11
pyHiM checkout on Linux x86_64, choose an unused destination and run:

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

This uses the branch's recorded CPU package selection with Cellpose 3 and
Spotiflow. The second command constrains shared packages to that selection while
adding Jupyter; JupyterLab and ipykernel are resolved when installed. IPython
8.18.1 is pinned because newer releases can require `typing-extensions` APIs
that are absent from this stack’s pinned version. The environment is
separate, but the editable pyHiM installation follows this checkout: switching
branches changes the source seen by the tutorial kernel. Use a separate checkout
if you need multiple source versions at the same time. Never reuse an existing
environment path for these commands.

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
