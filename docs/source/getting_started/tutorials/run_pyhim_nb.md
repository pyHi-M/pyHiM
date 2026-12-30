# Tutorial for pyHiM notebook

*A jupyter notebook is an interactive file where you can find both markdown text and executable code with its outputs displayed.*

*The main pyHiM tutorial is in this format.*

## Install and configure JupyterLab

1. Activate your [conda environment](../quick_install.md#create-conda-environment) for pyHiM:

```sh
conda activate pyHiM
```


```{note}
Replace `pyHiM` by your `environment name` if you called it something else.
```

2. Install a tool to manage jupyter notebook like [JupyterLab: <img src="notebooks/_static/Download-Icon.png" width="50"/>](https://jupyter.org/install#jupyterlab)
```sh
conda install jupyterlab ipykernel matplotlib-inline=0.1.7
```

The pyHiM Python 3.9 environment uses Matplotlib 3.5.1. Keep
`matplotlib-inline` at 0.1.7 in this environment: newer 0.2.x releases use a
Matplotlib `RcParams` API that is unavailable in Matplotlib 3.5.1. Install
JupyterLab and this compatible inline backend in the pyHiM environment before
starting JupyterLab.

3. Create a specific kernel to run pyHiM on JupyterLab with the correct environment:

```
ipython kernel install --user --name=pyHiM-kernel
```

## Open tutorial with JupyterLab

1. Download the {download}`notebook <notebooks/full_pyHiM_run.ipynb>` and the {download}`plotting helper <notebooks/jupyter_functions_plots.py>` from this documentation version.

2. Open a terminal inside your downloaded folder and activate your [conda environment](../quick_install.md#create-conda-environment) for pyHiM
```sh
conda activate pyHiM
```

3. Open pyHiM tutorial with JupiterLab (or jupyter notebook):
```sh
jupyter-lab full_pyHiM_run.ipynb
```

4. Once you spin up a jupyter lab from the `pyHiM` environment, select the `pyHiM-kernel` (click on panel Kernel > Change Kernel...) to be able to run *pyHiM* functions.

![select_kernel_screenshot](../../_static/select_kernel.png)

5. Now you can follow the tutorial by running each cell with the `run` icon (or `Shift+Enter` on keyboard):

![run_notebook_screenshot](../../_static/run_notebook.png)
