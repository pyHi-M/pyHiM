# Tutorial for pyHiM notebook

*A Jupyter notebook is an interactive file where you can find both explanatory text and executable code with its outputs displayed alongside it.*

The main pyHiM tutorial is provided in this format. The steps below create a
dedicated `uv` environment for the notebook. This keeps JupyterLab and tutorial
packages separate from the environment you use for your normal pyHiM runs.

## Create a dedicated tutorial environment

Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/) if it is
not already available. From the root of a pyHiM checkout, create and activate a
Python 3.9 environment named `.venv-tutorial`:

```sh
uv venv .venv-tutorial --python 3.9
```

Activate it on Linux or macOS:

```sh
source .venv-tutorial/bin/activate
```

Or in Windows PowerShell:

```powershell
.venv-tutorial\Scripts\Activate.ps1
```

Install the checked-out pyHiM source, the compatible traceratops release,
JupyterLab, and the tutorial dependencies into this environment:

```sh
uv pip install -e . "numpy==1.26.4"
uv pip install "traceratops @ git+https://github.com/pyHi-M/traceratops.git@v1.0.1" "tensorflow==2.19.0" jupyterlab ipykernel "matplotlib-inline==0.1.7"
```

The tested Python 3.9 stack uses NumPy 1.26.4 and Matplotlib 3.5.1.
`matplotlib-inline` 0.1.7 is pinned because 0.2.x uses an `RcParams` API that
Matplotlib 3.5.1 does not provide. NumPy 2.x is excluded by pyHiM's package
metadata because the Matplotlib 3.5.1 binary extension is built against NumPy
1.x.

Register this environment as a Jupyter kernel and launch JupyterLab:

```sh
python -m ipykernel install --user --name pyhim-tutorial --display-name "pyHiM tutorial (Python 3.9)"
jupyter lab
```

## Open and run the tutorial

1. Download the {download}`notebook <notebooks/full_pyHiM_run.ipynb>` and the
   {download}`plotting helper <notebooks/jupyter_functions_plots.py>` from this
   documentation version. Keep both files in the same folder.

2. In JupyterLab, open `full_pyHiM_run.ipynb` and select the kernel named
   **pyHiM tutorial (Python 3.9)** from the Kernel menu.

3. Run each cell with the Run button or `Shift+Enter`.

![select_kernel_screenshot](../../_static/select_kernel.png)

![run_notebook_screenshot](../../_static/run_notebook.png)
