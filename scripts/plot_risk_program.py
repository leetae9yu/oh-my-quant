"""Render aggregate-only evidence figures for the risk-model research report."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research/risk_lab"
LOCAL = ROOT / "data/processed/risk_lab"
COLORS = {"A": "#326ca8", "B": "#bf713e", "C": "#338570", "D": "#8868a9"}


def equity_scores() -> None:
    table = pd.read_csv(OUT / "equity_risk_model_summary.csv")
    features = ["base", "behavior", "fund", "liquidity"]
    labels = ["Price baseline", "+ Behavior", "+ Fundamentals", "+ Liquidity"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    for axis, family, title in zip(
        axes, ("hgb_poisson", "linear_poisson"),
        ("Histogram boosting", "Linear Poisson, alpha = 1"), strict=True,
    ):
        selected = table.loc[table.model_family.eq(family)].set_index("feature_set").loc[features]
        axis.scatter(labels, selected.month_equal_qlike, s=90,
                     color=["#79828c", "#326ca8", "#bf713e", "#338570"])
        axis.set_ylim(-3.05, -2.05)
        axis.set_title(title)
        axis.set_ylabel("Month-equal QLIKE (lower is better)")
        axis.tick_params(axis="x", rotation=15)
        for position, value in enumerate(selected.month_equal_qlike):
            axis.annotate(f"{value:.3f}", (position, value), xytext=(0, -17),
                          textcoords="offset points", ha="center", fontsize=9)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.18)
        axis.set_axisbelow(True)
    fig.suptitle("Predicting next-month squared returns | 312 months, identical scored universe")
    fig.supxlabel("2000-2025. Fundamentals use current-vintage accounting with publication lags.", fontsize=9)
    fig.savefig(OUT / "equity_second_moment_scores.png", dpi=180)
    plt.close(fig)


def metric_controls() -> None:
    table = pd.read_parquet(LOCAL / "metric_control_replications.parquet")
    table = table.loc[table.alpha.eq(0.05)]
    models = ["fixed_normal", "stale_21", "under_scale", "over_scale", "wrong_es_only"]
    labels = ["Fixed\nnormal", "Stale\n21 days", "Half\nscale", "Double\nscale", "Wrong\nES only"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    cases = ("gaussian", "student5", "garch", "variance_break")
    for axis, case in zip(axes.flat, cases, strict=True):
        values = table.loc[table.case.eq(case)].pivot(index="replication", columns="model", values="mean_fz")
        differences = values[models].sub(values.oracle, axis=0)
        mean = differences.mean()
        se = differences.std(ddof=1) / np.sqrt(len(differences))
        axis.bar(labels, mean, yerr=1.96 * se, color="#326ca8", capsize=3)
        axis.axhline(0, color="#30383f", linewidth=0.8)
        axis.set_title(case.replace("_", " ").title())
        axis.set_ylabel("Excess joint VaR/ES loss vs oracle")
        axis.set_yscale("symlog", linthresh=1e-5)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.18)
        axis.set_axisbelow(True)
    fig.suptitle("Known-truth controls | 100 paths per process, lower loss is better")
    fig.supxlabel("General FZ, alpha = 5%. Paired Monte Carlo 95% intervals. Symmetric-log axis, linear within +/- 0.00001.", fontsize=9)
    fig.savefig(OUT / "risk_metric_negative_controls.png", dpi=180)
    plt.close(fig)


def economic_frontiers() -> None:
    native = pd.read_csv(OUT / "native_full_period.csv")
    retail = pd.read_csv(OUT / "retail_full_period.csv")
    frames = (
        native.loc[native.cohort.eq("estimated_2000") & native.accounting.eq("taxed")],
        native.loc[native.cohort.eq("actual_2007") & native.accounting.eq("taxed")],
        retail.loc[retail.accounting.eq("taxed") & retail.sensitivity.eq("base")],
    )
    titles = ("A-D | 2000-2025, partly proxied", "A-D | 2007-2025, actual ETFs", "F | 2008-2025, global universe")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7), layout="constrained")
    for axis, frame, title in zip(axes, frames, titles, strict=True):
        spy = frame.loc[frame.candidate.eq("SPY")].iloc[0]
        qqq = frame.loc[frame.candidate.eq("QQQ")].iloc[0]
        groups: set[str] = set()
        for row in frame.itertuples(index=False):
            name = str(row.candidate)
            if name in ("SPY", "QQQ"):
                axis.scatter(row.vol, row.xirr, color="#20262d", marker="X", s=65, zorder=3)
                axis.annotate(name, (row.vol, row.xirr), xytext=(4, 6), textcoords="offset points", fontsize=9)
            else:
                group = name[0]
                label = f"Family {group}" if group not in groups else None
                if group == "F":
                    label = name.removeprefix("F_").replace("_", " ")
                color = (
                    {"F_base_monthly": "#326ca8", "F_expanded_monthly": "#bf713e", "F_expanded_weekly": "#338570"}[name]
                    if group == "F" else COLORS[group]
                )
                axis.scatter(row.vol, row.xirr, s=35, alpha=0.85, label=label,
                             color=color,
                             marker="^" if name.endswith("weekly") else "o")
                groups.add(group)
        axis.axvline(spy.vol, color="#7b858f", linestyle="--", linewidth=1)
        axis.axhline(qqq.xirr, color="#7b858f", linestyle="--", linewidth=1)
        axis.set_xlim(left=0)
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("Annualized KRW account volatility")
        axis.set_ylabel("After-tax KRW XIRR")
        axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(fontsize=8, loc="lower right")
        axis.grid(alpha=0.16)
    fig.suptitle("Economic usefulness is separate from forecast accuracy")
    fig.supxlabel("Dashed lines: matched SPY volatility and QQQ XIRR. Drawdown and CVaR are additional, separate gates.", fontsize=9)
    fig.savefig(OUT / "account_risk_return_frontiers.png", dpi=180)
    plt.close(fig)


def main() -> None:
    equity_scores()
    metric_controls()
    economic_frontiers()
    print("RISK FIGURES COMPLETE count=3", flush=True)


if __name__ == "__main__":
    main()
