"""Prepare preregistered hypothesis-C forecasts without running portfolios.

Usage: uv run python scripts/prepare_constrained_valuation.py
"""

from pathlib import Path

from omq.research.conditional_inputs import calendar_monthly, learning_daily
from omq.research.constrained_valuation import (
    PREDICTORS,
    expanding_valuation_forecasts,
)
from scripts.run_valuation_stage1 import monthly_rates, predictors

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "conditional_policy"


def main() -> None:
    """Build local C forecasts and coefficient diagnostics."""
    daily = learning_daily()
    monthly = calendar_monthly(daily)
    predictor_values, _ = predictors(monthly_rates())
    result = expanding_valuation_forecasts(
        predictor_values.loc[:, list(PREDICTORS)],
        monthly,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    result.forecasts.to_parquet(OUT / "c_forecasts.parquet", index=False)
    result.diagnostics.to_parquet(OUT / "c_diagnostics.parquet", index=False)
    message = (
        f"Wrote {len(result.forecasts)} forecasts and "
        + f"{len(result.diagnostics)} diagnostics to {OUT}"
    )
    print(message)


if __name__ == "__main__":
    main()
