# Tutorial for pyHiM notebook

*A jupyter notebook is an interactive file where you can find both markdown text and executable code with its outputs displayed.*

*The main pyHiM tutorial is in this format.*

## Install and configure JupyterLab

1. Activate the Python 3.11 pyHiM environment created by the
   [installation guide](../quick_install.md):

```sh
source .venv/bin/activate
```


```{note}
Replace `pyHiM` by your `environment name` if you called it something else.
```

2. Install [JupyterLab](https://jupyter.org/install#jupyterlab) and its kernel
   package into that environment:
```sh
uv pip install --python .venv/bin/python jupyterlab ipykernel
```

3. We recommend to create a specific kernel to run pyHiM on JupyterLab with the good environment:

```
python -m ipykernel install --user --name=pyhim-py311 --display-name "pyHiM (Python 3.11)"
```

## Open tutorial with JupyterLab

1. To download and unzip the pyHiM notebook with its python file, [click here: <img src="notebooks/_static/Download-Icon.png" width="50"/>](https://minhaskamal.github.io/DownGit/#/home?url=https://github.com/pyHi-M/pyHiM/tree/development/docs/source/getting_started/tutorials/notebooks)

2. Open a terminal inside your downloaded folder and activate the environment
   from the pyHiM checkout:
```sh
source /path/to/pyHiM/.venv/bin/activate
```

3. Open pyHiM tutorial with JupiterLab (or jupyter notebook):
```sh
jupyter-lab full_pyHiM_run.ipynb
```

4. Once JupyterLab starts, select `pyHiM (Python 3.11)` under Kernel > Change
   Kernel to run *pyHiM* functions.

![select_kernel_screenshot](../../_static/select_kernel.png)

5. Now you can follow the tutorial by running each cell with the `run` icon (or `Shift+Enter` on keyboard):

![run_notebook_screenshot](../../_static/run_notebook.png)
