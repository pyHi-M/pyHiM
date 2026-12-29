# Installation

|OS|Linux|Windows|Mac|
|:-:|:-:|:-:|:-:|
|**compatibility**|Yes|Yes|Yes|

## Install conda

*We use conda environment to avoid version problem between pyHiM dependencies and other applications.*

We recommend to download the lighter version `miniconda` if you only intend to use pyHiM without developing new applications.

- [Installing conda on Linux](https://conda.io/projects/conda/en/stable/user-guide/install/linux.html)
- [Installing conda on Windows](https://conda.io/projects/conda/en/stable/user-guide/install/windows.html)
- [Installing conda on macOS](https://docs.conda.io/projects/conda/en/stable/user-guide/install/macos.html)

## Create conda environment

Open a **terminal** (for Windows user: from the Start menu, open the **Anaconda Prompt**). Create a conda environment and activate it:
```
conda create -n pyHiM python=3.9
conda activate pyHiM
```

## Install pyHiM

```{warning}
To use the latest version (development), please follow the [developer installation](../contributor/dev_installation.md).
```

Install Git first so pip can fetch the compatible traceratops release.

```bash
python -m pip install "traceratops @ git+https://github.com/pyHi-M/traceratops.git@v1.0.1" "tensorflow==2.19.0" pyhim
```

See the [traceratops migration guide](../user_guide/modules/building_traces/traceratops_migration.md) for compatibility and command changes.

Verify both commands in the activated environment:

```bash
pyhim --help
trace_analyzer --help
```
