"""Fit the regime factor model and compare simulated paths with history.

Usage: uv run python -m scripts.check_factor_model OUT_DIR [PATHS]
Writes regimes.csv (per-regime annualized parameters), regime_by_year.csv
(share of weeks per regime), selection.csv (BIC by regime count) and
era.csv (stock-bond era share and persistence) and
validation.csv (historical statistic, simulated median/5%/95%, and the
historical value's simulated percentile) for bootstrap and Student-t draws.
"""

import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from omq.models.factor_data import load_factor_history
from omq.models.factors import (
    FACTORS, WEEK, FactorModel, fit_factor_model, simulate_eras, simulate_factors,
    simulate_regimes,
)

ROOT = Path(__file__).resolve().parents[1]
STATES = 4


def _mdd(log_returns: np.ndarray) -> float:
    wealth = np.exp(np.r_[0.0, np.cumsum(log_returns)])
    return float((wealth / np.maximum.accumulate(wealth) - 1).min())


def _stats(daily: np.ndarray) -> dict[str, float]:
    spy, qqq = daily[:, 0], daily[:, 0] + daily[:, 1]
    years = len(daily) / 252
    ten = 2520
    windows = range(0, len(daily) - ten + 1, 21)
    spy_ten = [_mdd(spy[i:i + ten]) for i in windows]
    corr = np.corrcoef(daily.T)
    abs_spy = np.abs(spy - spy.mean())
    yearly = spy[: int(years) * 252].reshape(int(years), 252)
    rolling = [
        np.corrcoef(daily[i:i + 252, 0], daily[i:i + 252, 3])[0, 1]
        for i in range(0, len(daily) - 252 + 1, 21)
    ]
    return {
        "spy_cagr": float(np.expm1(spy.sum() / years)),
        "qqq_cagr": float(np.expm1(qqq.sum() / years)),
        "spy_vol": float(spy.std() * np.sqrt(252)),
        "qqq_vol": float(qqq.std() * np.sqrt(252)),
        "gold_vol": float(daily[:, 4].std() * np.sqrt(252)),
        "fx_vol": float(daily[:, 5].std() * np.sqrt(252)),
        "d20y_vol_bp": float(daily[:, 3].std() * np.sqrt(252) * 1e4),
        "spy_full_mdd": _mdd(spy),
        "qqq_full_mdd": _mdd(qqq),
        "spy_10y_mdd_median": float(np.median(spy_ten)),
        "spy_10y_mdd_worst": float(np.min(spy_ten)),
        "spy_kurtosis": float(((spy - spy.mean()) ** 4).mean() / spy.var() ** 2),
        "spy_abs_autocorr_lag1_20": float(np.mean([
            np.corrcoef(abs_spy[:-lag], abs_spy[lag:])[0, 1] for lag in range(1, 21)
        ])),
        "years_spy_below_minus20": float((np.expm1(yearly.sum(axis=1)) < -0.2).sum()),
        "corr_spy_d20y": float(corr[0, 3]),
        "corr_spy_gold": float(corr[0, 4]),
        "corr_spy_fx": float(corr[0, 5]),
        "corr_spy_growth": float(corr[0, 1]),
        "share_1y_spy_d20y_corr_negative": float(np.mean(np.array(rolling) < 0)),
    }


def _write_model(out: Path, model: FactorModel, days: pd.DatetimeIndex) -> None:
    with (out / "regimes.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow((
            "regime", "week_share", "persistence", "mean_duration_weeks", "t_df",
            *[f"mean_ann_{f}" for f in FACTORS], *[f"vol_ann_{f}" for f in FACTORS],
            "corr_spy_d20y", "corr_spy_gold", "corr_spy_fx",
        ))
        shares = np.bincount(model.week_labels, minlength=STATES) / len(model.week_labels)
        for k in range(STATES):
            cov = model.hmm.covs[k]
            corr = cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
            stay = model.hmm.transition[k, k]
            writer.writerow((
                k, f"{shares[k]:.4f}", f"{stay:.4f}", f"{1 / (1 - stay):.1f}", model.t_df[k],
                *np.round(model.hmm.means[k] / WEEK * 252, 5),
                *np.round(np.sqrt(np.diag(cov) / WEEK * 252), 5),
                f"{corr[0, 3]:.3f}", f"{corr[0, 4]:.3f}", f"{corr[0, 5]:.3f}",
            ))
    week_days = days[::WEEK][: len(model.week_labels)]
    frame = pd.DataFrame({"year": week_days.year, "regime": model.week_labels})
    table = pd.crosstab(frame["year"], frame["regime"], normalize="index").round(3)
    table.to_csv(out / "regime_by_year.csv")
    np.savetxt(out / "transition.csv", model.hmm.transition, delimiter=",", fmt="%.5f")


def main() -> None:
    out = Path(sys.argv[1])
    paths = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    out.mkdir(parents=True, exist_ok=True)
    history = load_factor_history(ROOT)
    model = fit_factor_model(history.daily, history.yields, states=STATES)
    with (out / "selection.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("states", "loglik", "parameters", "bic"))
        for states in (2, 3, 4):
            fit = (
                model if states == STATES
                else fit_factor_model(history.daily, history.yields, states=states)
            )
            weeks = len(fit.week_labels)
            params = states * (states - 1) + states * (6 + 21) + states - 1
            writer.writerow((
                states, f"{fit.hmm.loglik:.1f}", params,
                f"{-2 * fit.hmm.loglik + params * np.log(weeks):.1f}",
            ))
    _write_model(out, model, history.days)
    with (out / "era.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("negative_corr_week_share", "stay_positive", "stay_negative"))
        writer.writerow((
            f"{model.week_eras.mean():.4f}", f"{model.era_transition[0, 0]:.4f}",
            f"{model.era_transition[1, 1]:.4f}",
        ))

    observed = _stats(history.daily)
    weeks = len(history.daily) // WEEK
    rng = np.random.default_rng(20260928)
    rows: list[list[str]] = []
    for method in ("bootstrap", "bootstrap_era", "student_t"):
        draws = [
            _stats(simulate_factors(
                model, simulate_regimes(model, weeks, rng), rng,
                "student_t" if method == "student_t" else "bootstrap",
                simulate_eras(model, weeks, rng) if method == "bootstrap_era" else None,
            ))
            for _ in range(paths)
        ]
        for key, value in observed.items():
            sample = np.array([draw[key] for draw in draws])
            rows.append([
                method, key, f"{value:.5f}", f"{np.median(sample):.5f}",
                f"{np.quantile(sample, 0.05):.5f}", f"{np.quantile(sample, 0.95):.5f}",
                f"{(sample < value).mean():.3f}",
            ])
    with (out / "validation.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("method", "statistic", "history", "sim_median", "sim_p05", "sim_p95",
                         "history_percentile"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
