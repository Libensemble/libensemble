from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("gpcam")

from gest_api.vocs import VOCS  # noqa: E402

from libensemble.gen_classes import gpCAM  # noqa: E402
from libensemble.gen_funcs.persistent_gpCAM import _compare_testpoints  # noqa: E402


def test_ingest_replaces_accumulated_gp_data(monkeypatch):
    gp = Mock()
    monkeypatch.setattr(gpCAM, "GP", Mock(return_value=gp))
    vocs = VOCS(variables={"x0": [0, 1]}, objectives={"f": "MINIMIZE"})
    gen = gpCAM.GP_CAM(vocs)

    batch = np.array([([0.1], 1.0)], dtype=[("x", float, (1,)), ("f", float)])
    gen.ingest_numpy(batch)
    batch = np.array([([0.2], 2.0)], dtype=batch.dtype)
    gen.ingest_numpy(batch)

    args, kwargs = gp.tell.call_args
    np.testing.assert_array_equal(args[0], [[0.1], [0.2]])
    np.testing.assert_array_equal(args[1], [1.0, 2.0])
    np.testing.assert_array_equal(kwargs["noise_variances"], [gen.noise, gen.noise])
    assert kwargs["append"] is False


@pytest.mark.parametrize("key", ["f(x)", "m(x)"])
def test_compare_testpoints_accepts_gpcam_posterior_keys(key):
    gp = Mock()
    gp.posterior_mean.return_value = {key: np.array([2.0, 4.0])}
    points = np.array([([0.1], 1.0), ([0.2], 2.0)], dtype=[("x", float, (1,)), ("f", float)])
    info = {}

    _compare_testpoints(gp, points, info)

    assert info["mean_squared_error"] == [2.5]
