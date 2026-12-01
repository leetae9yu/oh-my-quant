"""Test one fixed monthly Treasury yield-change prediction against zero change.

Usage: uv run python -m scripts.check_curve_forecast
No allocation is claimed before both causal predictive blocks beat random walk.
"""

import csv
import sys

from omq.strategies.curve_forecast import forecast_20y_change
from scripts.run_ridge_baseline import features

if __name__ == "__main__":
    writer = csv.writer(sys.stdout)
    writer.writerow((
        "first_month", "evaluation", "matured_months",
        "ridge_mse_percentage_points_squared", "zero_change_mse_percentage_points_squared",
    ))
    for first in ("2000-01-01", "2007-06-01"):
        result = forecast_20y_change(features, first, "2025-12-01")
        for label, start, end in (
            ("2021_2023", "2021-01", "2023-12"),
            ("2024_2025", "2024-01", "2025-11"),
        ):
            scored = [
                (result.predictions[month], result.targets[month])
                for month in result.predictions
                if start <= month <= end and month in result.targets
            ]
            if not scored:
                raise ValueError(f"No matured rate forecasts in {label}")
            writer.writerow((
                first, label, len(scored),
                sum((prediction - actual) ** 2 for prediction, actual in scored) / len(scored),
                sum(actual ** 2 for _, actual in scored) / len(scored),
            ))
