"""Prepare preregistered hypothesis-A monthly forecasts without portfolio tests.

Usage: uv run python -m scripts.prepare_joint_crash
"""

from pathlib import Path

from omq.research.joint_crash import FEATURES, JointCrashSpec, build_forecasts
from scripts.run_routing_multi import daily_inputs, month_end_indicators

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "processed" / "conditional_policy"
FORECAST_PATH = OUTPUT_DIR / "a_forecasts.parquet"
METADATA_PATH = OUTPUT_DIR / "a_chosen_c.parquet"
SPEC = JointCrashSpec()


def main() -> None:
    """Fit the frozen A models and write forecasts plus annual C choices."""
    daily = daily_inputs()
    indicators, event = month_end_indicators(daily)
    forecasts, metadata = build_forecasts(indicators.loc[:, list(FEATURES)], event, SPEC)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    forecasts.to_parquet(FORECAST_PATH, index=False)
    metadata.to_parquet(METADATA_PATH, index=False)
    print(f"wrote {len(forecasts)} monthly forecasts to {FORECAST_PATH}")
    print(f"wrote {len(metadata)} annual model selections to {METADATA_PATH}")


if __name__ == "__main__":
    main()
