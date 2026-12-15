"""Exercise optional ML dependencies without downloading pretrained weights.

These are execution checks, not segmentation-accuracy benchmarks. A normal
pyHiM installation without both optional packages skips this module's tests.
"""

from importlib.util import find_spec

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    find_spec("cellpose") is None or find_spec("spotiflow") is None,
    reason="Requires the Cellpose 3 / Spotiflow experimental environment",
)


def test_cellpose3_executes_alongside_stardist():
    from importlib.metadata import version

    from cellpose import models
    from stardist.models import StarDist2D, StarDist3D

    assert version("cellpose").split(".")[0] == "3"
    assert callable(StarDist2D) and callable(StarDist3D)
    model = models.CellposeModel(
        gpu=False, pretrained_model=False, model_type=None, mkldnn=False
    )
    image = np.random.default_rng(42).random((32, 32), dtype=np.float32)
    masks, _, _ = model.eval(
        image, channels=[0, 0], diameter=30, batch_size=1, niter=10
    )
    assert masks.shape == image.shape
    assert np.issubdtype(masks.dtype, np.integer)


@pytest.mark.parametrize("ndim", [2, 3])
def test_spotiflow_executes_in_2d_and_3d(ndim):
    from spotiflow.model import Spotiflow, SpotiflowModelConfig

    model = Spotiflow(SpotiflowModelConfig(is_3d=ndim == 3, initial_fmaps=4, levels=2))
    shape = (16, 16) if ndim == 2 else (12, 16, 16)
    image = np.random.default_rng(42).random(shape, dtype=np.float32)
    points, details = model.predict(
        image, device="cpu", prob_thresh=0.99, verbose=False
    )
    assert points.ndim == 2 and points.shape[1] == ndim
    assert details.heatmap.shape == image.shape
    assert np.isfinite(points).all()
