import numpy as np
import pytest
from collections.abc import Iterator
from contextlib import contextmanager

from omq.engine.native_decisions import NativePlan
from omq.engine.native_ledger import run_native_dca
from omq.research import adaptive_prediction_risk
from omq.research.adaptive_accounts import SignalPolicy
from omq.research.adaptive_features import feature_panel
from omq.research.adaptive_math import AdaptiveNumericalError
from omq.research.adaptive_prediction_common import monthly_fits
from omq.research.adaptive_prediction_garch import GJRParameters
from omq.research.adaptive_types import Array, PreparedSignals
from tests.test_adaptive_allocation import synthetic_bundle


def test_numerical_exception_keeps_its_traceback_through_context_managers() -> None:
    @contextmanager
    def scope() -> Iterator[None]:
        yield

    with pytest.raises(AdaptiveNumericalError) as caught:
        with scope():
            raise AdaptiveNumericalError("original_operation", "original_detail")
    assert caught.value.operation == "original_operation"
    assert caught.value.detail == "original_detail"


def test_one_failed_fit_does_not_cancel_later_registered_annual_fits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = synthetic_bundle(1300)
    schedule = monthly_fits(bundle.native.closes)
    epochs = [position for position in schedule if position >= 504]
    first = epochs[0]
    later = [position for position in epochs[1:] if schedule[position].month == 1]
    calls: list[int] = []
    failed = False

    def fixed_fit(returns: Array, symmetric: bool = False) -> tuple[GJRParameters, float]:
        nonlocal failed
        calls.append(len(returns))
        if not symmetric and not failed:
            failed = True
            raise AdaptiveNumericalError("P06_fit", "controlled nonconvergence")
        return GJRParameters(1e-6, .03, .90, 0), .0001

    monkeypatch.setattr(adaptive_prediction_risk, "fit_gjr", fixed_fit)
    treatment, control = adaptive_prediction_risk.prepare_risk(bundle, feature_panel(bundle), "P06")
    assert np.all(treatment.forecasts["fit_failure"][first:later[0]] == 1)
    assert not treatment.ready[first:later[0]].any()
    assert control.ready[first:later[0]].all()
    assert treatment.ready[later[0]]
    # A failed fit cannot trigger a new start in February or any other extra month.
    assert set(calls) == {min(position, 1260) for position in (first, *later)}


def test_failed_annual_fit_never_uses_readiness_cash_in_an_investor_account() -> None:
    bundle = synthetic_bundle()
    n = len(bundle.native.closes)
    signal = PreparedSignals(
        "P06", np.full((n, 24), np.nan), np.ones(n, bool), np.zeros(n, bool),
        {"fit_failure": np.ones(n)},
    )
    with pytest.raises(AdaptiveNumericalError, match="fit"):
        _ = run_native_dca(
            bundle.native, NativePlan("2000-01-01", "2000-02-01"),
            policy_factory=lambda: SignalPolicy(bundle, signal),
        )
