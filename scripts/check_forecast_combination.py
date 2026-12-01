"""Run the preregistered C1 equal-mean forecast screen without portfolio tests.

Usage: uv run python -m scripts.check_forecast_combination
"""

from pathlib import Path

import pandas as pd

from omq.research.forecast_combination import (
    CombinationSpec,
    EvaluationPeriod,
    build_combination_schedule,
    evaluate_combination,
    load_or_build_forecasts,
    passes_all_six,
    write_schedule_if_passed,
)
from omq.research.paired_bootstrap import BootstrapSpec
from scripts.run_routing_multi import (
    BLOCK_A,
    BLOCK_B,
    DISCOVERY,
    INDICATORS,
    LAG_MONTHS,
    TRAIN_FROM,
    daily_inputs,
    month_end_indicators,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "research" / "regime_mapping"
CACHE_PATH = ROOT / "data" / "processed" / "regime_mapping" / "combination_forecasts.parquet"
METRICS_PATH = OUTPUT_DIR / "combination_screen.csv"
SCHEDULE_PATH = CACHE_PATH.parent / "combination_schedule.json"

SPEC = CombinationSpec(
    indicators=INDICATORS,
    first_forecast=DISCOVERY[0],
    lag_months=LAG_MONTHS,
    min_train=120,
    on_multiple=1.5,
)
PERIODS = (
    EvaluationPeriod("DISCOVERY", *DISCOVERY),
    EvaluationPeriod("BLOCK_A", *BLOCK_A),
    EvaluationPeriod("BLOCK_B", *BLOCK_B),
)
BOOTSTRAP = BootstrapSpec(block_months=12, repetitions=2_000, seed=20_261_002)
EXECUTION_MONTHS = pd.period_range("2000-01", "2025-12", freq="M")


def main() -> None:
    """Write C1 forecast diagnostics and a schedule only after six strict wins."""
    daily = daily_inputs()
    indicators, event = month_end_indicators(daily)
    indicators = indicators.loc[indicators.index >= TRAIN_FROM]
    event = event.loc[event.index >= TRAIN_FROM]
    forecasts, cache_hit = load_or_build_forecasts(CACHE_PATH, indicators, event, SPEC)
    metrics = evaluate_combination(forecasts, SPEC, PERIODS, BOOTSTRAP)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(METRICS_PATH, index=False, float_format="%.10f")
    with pd.option_context("display.width", 240, "display.max_columns", 30):
        print(metrics.to_string(index=False))
    print(f"forecast_cache={'hit' if cache_hit else 'rebuilt'} path={CACHE_PATH}")

    if not passes_all_six(metrics):
        SCHEDULE_PATH.unlink(missing_ok=True)
        print("C1_equal_mean NO_PASS; schedule and portfolio screen not run.")
        return

    schedule = build_combination_schedule(forecasts, SPEC, EXECUTION_MONTHS)
    _ = write_schedule_if_passed(metrics, schedule, SCHEDULE_PATH)
    print(f"C1_equal_mean PASS; schedule written to {SCHEDULE_PATH}")


if __name__ == "__main__":
    main()
