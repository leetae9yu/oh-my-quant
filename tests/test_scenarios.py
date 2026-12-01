import numpy as np
import pandas as pd
import pytest

from omq.models.factors import fit_factor_model
from omq.models.scenarios import Segment, compose


def _model_and_days():
    rng = np.random.default_rng(11)
    daily = np.vstack([
        rng.normal(0.0, 0.01 if block % 2 == 0 else 0.04, (200, 6)) for block in range(10)
    ])
    walk = 0.0005 * rng.standard_normal((len(daily), 2)).cumsum(axis=0)
    model = fit_factor_model(daily, np.array([0.03, 0.045]) + walk, states=2, seed=0)
    return model, pd.bdate_range("2000-01-03", periods=len(daily)), rng


def test_segments_concatenate_history_and_forced_regimes() -> None:
    model, days, rng = _model_and_days()

    path = compose(model, days, [
        Segment(history=(str(days[0].date()), str(days[9].date()))),
        Segment(weeks=40, regime=1),
    ], rng)

    # Then: the first 10 rows are history verbatim, then 40 stress weeks follow.
    assert path.shape == (10 + 200, 6)
    assert np.array_equal(path[:10], model.daily[:10])
    assert path[10:].std() > 3 * model.daily[:200].std()


def test_forced_era_removes_the_era_yield_drift() -> None:
    model, days, rng = _model_and_days()
    eras = np.zeros(len(model.week_eras), dtype=np.int64)
    eras[::2] = 1
    object.__setattr__(model, "week_eras", eras)
    shifted = model.daily.copy()
    weeks = shifted.reshape(-1, 5, 6)
    weeks[eras == 1, :, 2] += 0.001
    object.__setattr__(model, "daily", shifted)

    path = compose(model, days, [Segment(weeks=400, era=1)], rng)

    assert path[:, 2].mean() == pytest.approx(model.daily[:, 2].mean(), abs=2e-4)


def test_random_segment_continues_from_the_previous_regime() -> None:
    model, days, rng = _model_and_days()

    path = compose(model, days, [Segment(weeks=5, regime=0), Segment(weeks=5)], rng)

    assert path.shape == (50, 6)
    assert path[:25].std() == pytest.approx(0.01, rel=0.35)
