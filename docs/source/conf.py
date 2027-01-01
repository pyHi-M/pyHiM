# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import os
import sys

nbsphinx_execute = "never"
# Sphinx import all module with autodoc but don't need these modules to build API doc
autodoc_mock_imports = [
    "pympler",
    "traceratops",
    "apifish",
    "dask",
    "tqdm",
    "astropy",
    "tifffile",
    "scipy",
    "sklearn",
    "photutils",
    "stardist",
    "csbdeep",
    "numba",
    "pylab",
    "skimage",
    "pandas",
    "seaborn",
    "roipoly",
    "cellpose",
    "tensorflow",
    "torch",
]

sys.path.insert(0, os.path.abspath("../../src/"))
sys.path.insert(0, os.path.abspath("../../src/postProcessing/"))
sys.path.insert(0, os.path.abspath("../../src/toolbox/"))
sys.path.insert(0, os.path.abspath("../../src/toolbox/file_handling/"))

# -- Project information -----------------------------------------------------

project = "pyHiM"
copyright = "2022, Marcelo Nollmann, Xavier Devos"
author = "Marcelo Nollmann, Xavier Devos"

# The full version, including alpha/beta/rc tags
from _version import __version__  # noqa: E402

release = __version__


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "sphinx.ext.autodoc",  # include documentation from docstring
    "sphinx.ext.napoleon",  # allow google or numpy docstring
    "myst_parser",  # parse markdown files to be understood by sphinx
    "sphinxcontrib.mermaid",  # mermaid extension for MyST
    "sphinx_panels",  # for creating panels like pandas or numpy main doc page
    "nbsphinx",  # include jupyter notebook file, WARNING: incompatible with mermaid on ReadTheDocs
    "IPython.sphinxext.ipython_console_highlighting",  # Resolve highlighting "literal_block" bug
]

mermaid_output_format = "png"

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ["_build", "**.ipynb_checkpoints"]


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = "sphinx_book_theme"

html_context = {"default_mode": "light"}

html_theme_options = {
    "repository_url": "https://github.com/pyHi-M/pyHiM",
    "use_repository_button": True,
    "use_edit_page_button": False,
    "path_to_docs": "docs",
    "logo_only": True,
}

html_logo = "_static/logo_pyHiM.png"

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["_static"]

# You can use header bookmark links, locally;
# [](#header-anchor), or cross-file [](path/to/file.md#header-anchor).
# To achieve this, use the myst_heading_anchors = DEPTH configuration option,
# where DEPTH is the depth of header levels for which you wish to generate links.
# https://myst-parser.readthedocs.io/en/latest/syntax/optional.html?highlight=anchor#auto-generated-header-anchors
myst_heading_anchors = 4

# The legacy NumPy-style docstrings contain descriptive type labels and
# dataclasses-json-generated names that are not Python API cross-references.
nitpicky = True
nitpick_ignore = [
    ("py:class", target)
    for target in (
        "2D np array",
        "2D np array where each pixel contains the label of the mask segmented. Background: 0",
        "A",
        "Allow to save outputs",
        "Boolean",
        "CatchAllVar",
        "Dask.Client",
        "DataFrame",
        "Dict with file_parts.",
        "Dictionary",
        "List of numpy ndarray",
        "N-dimensional array",
        "NPY 3D array",
        "NPY int64 array",
        "None.",
        "Parameters Class",
        "Parameters class",
        "TYPE",
        "Table",
        "array-like",
        "astropy Table",
        "astropy.table.Table",
        "class",
        "dask CLient",
        "dataclasses_json.mm.SchemaF",
        "default 1.0",
        "distributed.Client",
        "figure handle",
        "iterator",
        "list of npy arrays",
        "list of str",
        "ndarray",
        "np array",
        "np.ndarray",
        "npy array",
        "numpy array",
        "numpy.ndarray",
        "collections.abc.Iterator",
        "queue.Queue",
        "pandas.DataFrame",
        "photutils.segmentation.SegmentationImage",
        "scipy.spatial.Voronoi",
        "matplotlib.figure.Figure",
        "optional",
        "queue of futures matching the type of input.",
        "sc_distance_table",
        "string",
    )
]
