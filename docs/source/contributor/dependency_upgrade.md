# Python 3.11 dependency upgrade investigation

The default installation uses the upgraded Python 3.11 scientific stack below.
The canonical [installation guide](../getting_started/quick_install.md) explains
fresh installs, parallel checkouts and migration. These instructions describe
source installations, not a new PyPI release.

| Package | Original migration selection | Upgraded selection |
| --- | --- | --- |
| apiFISH | Git source, metadata 0.8.0 | Compatible Git revision, metadata 0.8.0 |
| Astropy | 6.0.1 | 7.2.4 |
| NumPy | 1.24.3 | 1.24.3 |
| SciPy | 1.11.4 | 1.15.3 |
| Matplotlib | 3.8.4 | 3.10.9 |
| Numba / llvmlite | 0.59.1 / 0.42.0 | 0.68.1 / 0.50.0 |
| Photutils | 1.13.0 | 1.13.0 |
| scikit-image / scikit-learn | 0.26.0 / 1.9.1 | Unchanged |
| TensorFlow / Addons | 2.12.1 / 0.20.0 | Unchanged |
| StarDist / CSBDeep | 0.9.2 / 0.8.2 | Unchanged |
| Big-FISH | 0.6.2 | Unchanged |

Other versions are recorded in `requirements-py311-resolved.txt`. The scientific
ranges are in `constraints-py311.txt`. `pyproject.toml` raises Python 3.11 floors,
retains legacy bounds below 3.11 and declares TensorFlow directly: pyHiM uses
StarDist independently of apiFISH. The package still declares Python `>=3.9`;
this environment is narrower, because the selected apiFISH source requires
`>=3.11,<3.12` and traceratops requires `>=3.11`. Other Python versions need
separate validation.

## Why apiFISH is pinned for Python 3.11

`apifish >= 0.7.0` was a lower bound, not a pin to 0.7. The earlier migration
already installed Git source whose metadata reports 0.8.0. Raising that minimum
does not supply a compatible PyPI release; use the explicit Git requirement.

The upstream branch named `python-3.11` has since changed to require Python
`>=3.13,<3.14` and pin Astropy 8.0.3, NumPy 2.4.6 and SciPy 1.17.1. Following that
moving head now breaks a Python 3.11 installation. The standard requirements
therefore retain the previously validated apiFISH commit
`32cd55c1b87622a7e0306cdf025bfb87f8318fea`. traceratops still follows `dev`.
The file is not a fully immutable lockfile: that Git source moves and pyHiM is
editable. Update apiFISH deliberately after checking its Python metadata.

That pinned apiFISH revision requires NumPy `<2`, TensorFlow `>=2.12.1,<2.13`
and Addons 0.20.0. TensorFlow 2.12.1 restricts NumPy to `<=1.24.3`. Astropy 8
requires NumPy `>=2`, so it cannot be substituted into the standard environment.
A newer apiFISH revision that merely removes TensorFlow/Addons/Big-FISH must also
allow NumPy 2 before it can unlock Astropy 8.

## Why Photutils stays below 2

The earlier unrestricted resolution selected Photutils 2.2.0. Its full suite
completed with 35 passed and one failed: `DAOStarFinder` removed the `sky` column
and added `daofind_mag`, changing localization output. Photutils 3 also renames
columns such as `xcentroid` to `x_centroid`. With Photutils 1.13 retained, the
earlier upgraded environment passed all 36 tests. Supporting new Photutils
requires an explicit output-schema migration and scientific validation. No
fixtures or assertions were relaxed to accept the changed output.

## Experimental Astropy 8 / NumPy 2 profile

The earlier investigation also tested a temporary apiFISH copy at the compatible
commit above, modifying only its metadata: remove TensorFlow, Addons and Big-FISH,
and replace the NumPy restriction with `>=2,<3`. This is a feasibility experiment,
not validation of a released apiFISH version or of its current branch head.

With Photutils 1.13 retained, Astropy 8.0.3, NumPy 2.4.6, SciPy 1.17.1,
Matplotlib 3.11.2, Numba 0.68.1 and TensorFlow 2.22.0/Keras 3.16.0 passed the
historical 36-test suite on Debian 13 x86_64 CPU. Big-FISH and TensorFlow Addons
were absent; pyHiM still needs TensorFlow for StarDist. Windows, macOS, GPU and
biological accuracy were not established by that check.

`requirements-py311-modern-experimental.txt` restores the principal tested pins;
its transitive dependencies are not all pinned. Supply your actual new apiFISH
checkout explicitly, with Python 3.11-compatible metadata. The current upstream
branch head cannot be used because it requires Python 3.13. Do not apply the
standard scientific constraints or use the standard installer for this profile:

```bash
uv python install 3.11
uv venv --python 3.11 .venv-py311-modern
env -u PYTHONPATH uv pip install --python .venv-py311-modern/bin/python \
  -e . -e /absolute/path/to/new-apiFISH -r requirements-py311-modern-experimental.txt
env -u PYTHONPATH uv pip check --python .venv-py311-modern/bin/python
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg .venv-py311-modern/bin/python -c \
  'import numpy, astropy, tensorflow, pyHiM; from stardist.models import StarDist3D; from apifish.image import projection; print(numpy.__version__, astropy.__version__, tensorflow.__version__); print(pyHiM.__file__, projection.__file__)'
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg .venv-py311-modern/bin/pyhim --help
git submodule update --init --recursive
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg \
  .venv-py311-modern/bin/python -m pytest tests/ -vv
```

Keep both editable source checkouts separate from installations that must remain
operational. Resolve all dependencies together; do not bypass metadata with
`--no-deps`. Test the real apiFISH changes and a full pipeline before adopting
this profile. Newer absolute package releases can require Python 3.12 or newer;
this investigation targets Python 3.11.

## Validation and release boundary

Historical results above describe source at `1ae9a02`, before subsequent
watershed fixes. They are separate from validation repeated when publishing this
installation update; see its pull request for current install, preservation and
full-suite results. The source update does not itself validate a full biological
pipeline. The maintainer performs that check before merging into `development`.

To reproduce the standard upgraded selection in a new destination, run from the
repository root:

```bash
bash install_pyhim_uv.sh .venv-py311-upgraded
git submodule update --init --recursive
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg \
  .venv-py311-upgraded/bin/python -m pytest tests/ -vv
```

For a new constrained resolution and intentional Git dependency updates, see
[Developer installation](dev_installation.md). `uv sync` does not automatically
consume the requirements or constraints files.

## Cellpose/Spotiflow branch integration

The existing CPU, CUDA 11.8 and CUDA 12.8 dependency files retain their tested
package selections. On this branch, the Python 3.11 metadata minima for Astropy,
Matplotlib, Numba and SciPy accept those selections (6.0.1, 3.10.8, 0.59.1 and
1.11.4 respectively). The standard installer still selects the newer versions
in the table through `requirements-py311-resolved.txt` and `constraints-py311.txt`.
The branch's `pyHiM:cli` entry point and pinned traceratops revision are retained.

To regenerate optional environment files, the existing `.in` source now includes
`environments/py311-cellpose3-spotiflow-base.txt`, independently of the upgraded
general requirements. The documented override files still select the matching
apiFISH, traceratops and framework variants. Follow the
[Cellpose/Spotiflow guide](cellpose3_spotiflow_environment.md) and
[NVIDIA guide](nvidia_gpu_environment.md) for those installers and regeneration
commands. Do not mix the optional environment files with the general scientific
constraints. GPU execution still needs validation on the target hardware.
