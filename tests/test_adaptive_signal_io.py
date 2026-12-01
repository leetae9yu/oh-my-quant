from pathlib import Path

import numpy as np
import pytest

from omq.research.adaptive_math import AdaptiveNumericalError
from omq.research.adaptive_signal_io import cache_status, load_signals, save_signals
from omq.research.adaptive_types import PreparedSignals


def test_pickle_free_pair_preserves_readiness_forecasts_and_rejects_stale_source(tmp_path: Path) -> None:
    weights = np.zeros((4, 24))
    weights[:, -1] = 1
    pair = tuple(
        PreparedSignals(name, weights, np.array([False, True, True, True]), np.array([False, False, True, True]), {
            "variance21": np.full((4, 23), .01),
        }) for name in ("P01", "C_P01")
    )
    save_signals(tmp_path, (pair[0], pair[1]), "source-a")
    assert cache_status(tmp_path, "P01", "source-a") == "complete"
    assert cache_status(tmp_path, "P01", "source-b") == "missing"
    loaded = load_signals(tmp_path, "P01", "source-a")
    for original, restored in zip(pair, loaded, strict=True):
        np.testing.assert_array_equal(original.weights, restored.weights)
        np.testing.assert_array_equal(original.computed, restored.computed)
        np.testing.assert_array_equal(original.forecasts["variance21"], restored.forecasts["variance21"])
    with pytest.raises(AdaptiveNumericalError, match="fingerprint"):
        load_signals(tmp_path, "P01", "source-b")
    save_signals(tmp_path, (pair[0], pair[1]), "source-b")
    assert (tmp_path / "source-a" / "P01.npz").exists()
    assert (tmp_path / "source-b" / "P01.npz").exists()
    np.testing.assert_array_equal(load_signals(tmp_path, "P01", "source-a")[0].weights, pair[0].weights)
