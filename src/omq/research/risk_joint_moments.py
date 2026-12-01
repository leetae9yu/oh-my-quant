"""Secondary fixed-vector covariance scores; not additional primary hypotheses."""

import numpy as np
import pandas as pd

from omq.research.risk_forecasts import HORIZONS, LAMBDA, WINDOW, RiskForecastError
from omq.research.risk_program_inputs import ASSETS
from omq.research.risk_scores import multivariate_qlike


def joint_moment_forecasts(
    returns: pd.DataFrame, currency: str, first_origin: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Compare diagonal/full counterparts of the registered N252 and EN94 moments.

    All four covariance variants share the same four assets and rolling mean.
    The 21-session covariance uses the registered horizon-times-covariance
    approximation, not a forecast of the future volatility path.
    """
    if tuple(returns.columns) != ASSETS or len(returns) < 2 * WINDOW:
        raise RiskForecastError("Joint scores require SPY/QQQ/GLD/BIL and 504 observations")
    values = returns.to_numpy(dtype=float)
    if not np.isfinite(values).all() or returns.index.has_duplicates or not returns.index.is_monotonic_increasing:
        raise RiskForecastError("Joint returns must be finite on a unique ordered calendar")
    covariance = np.cov(values[:WINDOW], rowvar=False, ddof=1)
    rows: list[dict[str, str | float | int | pd.Timestamp | list[float] | None]] = []
    for position in range(WINDOW, len(values)):
        mean_before = values[position - WINDOW:position].mean(axis=0)
        innovation = values[position] - mean_before
        covariance = LAMBDA * covariance + (1 - LAMBDA) * np.outer(innovation, innovation)
        origin = pd.Timestamp(returns.index[position])
        if position < 2 * WINDOW - 1 or (first_origin is not None and origin < first_origin):
            continue
        history = values[position - WINDOW + 1:position + 1]
        mean = history.mean(axis=0)
        sample = np.cov(history, rowvar=False, ddof=1)
        candidates = {
            "N252_diagonal": np.diag(np.diag(sample)),
            "N252_full": sample,
            "EN94_diagonal": np.diag(np.diag(covariance)),
            "EN94_full": covariance,
        }
        for horizon in HORIZONS:
            end = position + horizon
            label_end = pd.Timestamp(returns.index[end]) if end < len(values) else None
            realization = values[position + 1:end + 1].sum(axis=0) if label_end is not None else None
            for model, matrix in candidates.items():
                forecast_covariance = horizon * matrix
                score = float("nan")
                status = "unobserved_label" if label_end is None else "complete"
                if realization is not None:
                    try:
                        # A positive determinant alone cannot certify definiteness.
                        _ = np.linalg.cholesky(forecast_covariance)
                        score = multivariate_qlike(realization, horizon * mean, forecast_covariance)
                    except np.linalg.LinAlgError:
                        status = "nonpositive_covariance"
                rows.append({
                    "currency": currency, "model": model, "horizon": horizon,
                    "origin": origin, "label_end": label_end,
                    "mean": (horizon * mean).tolist(),
                    "covariance": forecast_covariance.ravel().tolist(),
                    "score": score, "status": status,
                })
    return pd.DataFrame(rows)
