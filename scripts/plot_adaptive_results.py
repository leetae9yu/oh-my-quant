"""Render complete aggregate comparisons, never selected strategy-only plots."""

import argparse
import json
from pathlib import Path
from typing import cast

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from omq.research.adaptive_registry import registered_policies
from omq.research.adaptive_types import Array

ROOT = Path(__file__).resolve().parents[1]
COLORS = ("#176B87", "#9D5C0D", "#6554A4", "#2E7D32", "#B23A48")
FAMILIES = ("Prediction", "Trend / allocation", "Online uncertainty", "Exposure feedback", "Execution")


def family(policy: str) -> int:
    number = int(policy[1:3])
    return 0 if number <= 6 else 1 if number <= 11 else 2 if number <= 16 else 3 if number <= 20 else 4


def plot_frontier(directory: Path, verdicts: pd.DataFrame, accounts: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
    labels = ("2000: estimated-tax cohort", "2007: actual-ETF cohort", "2010: auxiliary cohort")
    for ax, first, label in zip(axes, ("2000-01", "2007-06", "2010-01"), labels, strict=True):
        panel = verdicts[verdicts["first"].eq(first) & verdicts.accounting.eq("taxed")]
        valid = panel[panel.evaluated]
        baseline = accounts[
            accounts.full_sample & accounts["first"].eq(first) & accounts.accounting.eq("taxed")
            & accounts.policy.isin(("SPY", "QQQ"))
        ].set_index("policy")
        reference: Array = baseline.loc[["SPY", "QQQ"], ["vol", "xirr"]].to_numpy(dtype=float)
        spy_vol, qqq_return = reference.item((0, 0)), reference.item((1, 1))
        ax.axvline(100 * spy_vol, color="#555555", linestyle="--", linewidth=1)
        ax.axhline(100 * qqq_return, color="#555555", linestyle=":", linewidth=1)
        points: Array = valid[["vol", "xirr", "mdd_improvement", "cvar_improvement"]].to_numpy(dtype=float)
        for index, policy in enumerate(valid.policy.astype(str)):
            name = str(policy)
            color = COLORS[family(name)]
            safe_tail = points.item((index, 2)) > 0 and points.item((index, 3)) > 0
            marker = {"W": "o", "D": "^", "M": "s"}[name[-1]]
            ax.scatter(
                100 * points.item((index, 0)), 100 * points.item((index, 1)), marker=marker, s=39,
                facecolors=color if safe_tail else "none", edgecolors=color, linewidths=1.2,
            )
        for index, name in enumerate(("SPY", "QQQ")):
            coordinates = (100 * reference.item((index, 0)), 100 * reference.item((index, 1)))
            ax.scatter(*coordinates,
                       marker="x", s=55, color="black", linewidths=1.5)
            ax.annotate(name, coordinates,
                        xytext=(4, 4), textcoords="offset points", fontsize=8)
        ax.set(title=f"{label}\n{len(valid)} / 48 evaluated", xlabel="Annual KRW volatility (%)", ylabel="After-tax KRW XIRR (%)")
        ax.grid(alpha=.18)
    handles = [Line2D([], [], marker="o", linestyle="", color=color, label=name)
               for color, name in zip(COLORS, FAMILIES, strict=True)]
    handles += [Line2D([], [], marker=marker, linestyle="", color="#555555", label=cadence)
                for marker, cadence in (("^", "Daily"), ("o", "Weekly"), ("s", "Monthly"))]
    fig.legend(handles=handles, loc="outside lower center", ncol=8, fontsize=8)
    fig.suptitle("Matched-account return and risk | filled markers also beat SPY MDD and CVaR", fontsize=12)
    fig.savefig(directory / "adaptive_return_risk_frontier.png", dpi=160)
    plt.close(fig)


def plot_annual(directory: Path, annual: pd.DataFrame) -> None:
    names = ["SPY", "QQQ", *(spec.name for spec in registered_policies())]
    panel = annual[annual.cohort.eq("2000-01") & annual.policy.isin(names)]
    values = panel.pivot(index="policy", columns="year", values="net_twr").reindex(index=names, columns=range(2000, 2026))
    fig, ax = plt.subplots(figsize=(14, 13), layout="constrained")
    palette = plt.get_cmap("BrBG").copy()
    palette.set_bad("#d5d5d5")
    image = ax.imshow(values.to_numpy(dtype=float) * 100, aspect="auto", cmap=palette, vmin=-40, vmax=40)
    ax.set_yticks(np.arange(len(names)), names, fontsize=8)
    ax.set_xticks(np.arange(26), [str(year) for year in range(2000, 2026)], rotation=90, fontsize=8)
    ax.set_title("Every calendar year: net KRW TWR, estimated-tax 2000 cohort\nGray = unavailable full account; terminal liquidation is excluded from the risk path", fontsize=11)
    fig.colorbar(image, ax=ax, label="Annual net TWR (%) | color clipped at +/-40")
    fig.savefig(directory / "adaptive_annual_return_heatmap.png", dpi=150)
    plt.close(fig)


def plot_rolling(directory: Path, stability: pd.DataFrame) -> None:
    names = [spec.name for spec in registered_policies()]
    panel = stability.copy()
    panel["window"] = panel.cohort.astype(str) + " / " + panel.years.astype(str) + "y"
    panel.loc[panel.evaluated_windows.eq(0), "confirmed_fraction_of_all_windows"] = np.nan
    columns = ["2000-01 / 10y", "2000-01 / 15y", "2007-06 / 10y", "2007-06 / 15y"]
    values = panel.pivot(index="policy", columns="window", values="confirmed_fraction_of_all_windows").reindex(index=names, columns=columns)
    fig, ax = plt.subplots(figsize=(8, 12), layout="constrained")
    palette = plt.get_cmap("YlGnBu").copy()
    palette.set_bad("#d5d5d5")
    image = ax.imshow(values.to_numpy(dtype=float) * 100, aspect="auto", cmap=palette, vmin=0, vmax=100)
    ax.set_yticks(np.arange(len(names)), names, fontsize=8)
    ax.set_xticks(np.arange(4), columns, rotation=20, ha="right", fontsize=9)
    ax.set_title("All four strict investor gates confirmed\nDenominator: every registered window; gray: no evaluated window", fontsize=11)
    fig.colorbar(image, ax=ax, label="Confirmed windows (%) | overlapping, not independent trials")
    fig.savefig(directory / "adaptive_rolling_goal_stability.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--directory", type=Path, default=ROOT / "research/adaptive_models")
    args = parser.parse_args()
    directory = cast(Path, args.directory)
    manifest = json.loads((directory / "adaptive_results_manifest.json").read_text())
    plot_frontier(
        directory, pd.read_csv(directory / "adaptive_full_sample_verdicts.csv"),
        pd.read_csv(directory / "adaptive_account_summary.csv"),
    )
    plot_annual(directory, pd.read_csv(directory / "adaptive_annual_returns.csv"))
    if manifest["status"] == "complete_registered_experiment":
        plot_rolling(directory, pd.read_csv(directory / "adaptive_rolling_stability.csv"))
    print(f"ADAPTIVE PLOTS COMPLETE directory={directory}", flush=True)


if __name__ == "__main__":
    main()
