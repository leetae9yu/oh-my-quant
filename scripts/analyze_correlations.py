"""Generate KST-indexed weekly correlation diagnostics and PNG charts.

Usage: uv run python scripts/analyze_correlations.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from omq.data.panel import kst_closes

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research" / "correlation"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update(
    {
        "font.family": "Noto Sans CJK KR",
        "axes.unicode_minus": False,
        "figure.facecolor": "#f8fafc",
        "axes.facecolor": "#ffffff",
        "savefig.facecolor": "#f8fafc",
        "font.size": 10,
    }
)

usd = pd.read_parquet(ROOT / "data/processed/returns_usd.parquet")
krw = pd.read_parquet(ROOT / "data/processed/returns_krw.parquet")
yields = pd.read_parquet(ROOT / "data/raw/treasury_yields.parquet")
weekly_usd = (1 + usd).resample("W-SAT").prod() - 1
weekly_krw = (1 + krw).resample("W-SAT").prod() - 1

episodes = {
    "닷컴 붕괴": ("2000-03-01", "2002-10-31"),
    "금융위기": ("2007-10-01", "2009-03-31"),
    "코로나 충격": ("2020-02-01", "2020-06-30"),
    "인플레·금리 급등": ("2022-01-01", "2022-12-31"),
}


def heatmap(ax: plt.Axes, corr: pd.DataFrame, title: str) -> None:
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(corr.columns)), corr.columns)
    ax.set_yticks(range(len(corr.index)), corr.index)
    ax.set_title(title, fontweight="bold", pad=12)
    for (row, col), value in np.ndenumerate(corr.to_numpy()):
        ax.text(col, row, f"{value:.2f}", ha="center", va="center",
                color="white" if abs(value) > 0.58 else "#172a3a")
    ax.figure.colorbar(im, ax=ax, shrink=0.78, label="상관계수")


fig, axs = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
heatmap(axs[0], weekly_usd.corr(), "달러 기준 | 주간 수익률")
heatmap(axs[1], weekly_krw.corr(), "원화 기준 | 주간 수익률")
fig.suptitle("원화로 보면 공통 환율 효과 때문에 분산효과가 달라진다", fontsize=16, fontweight="bold")
fig.savefig(OUT / "01_currency_correlation.png", dpi=170)
plt.close(fig)

fig, axs = plt.subplots(2, 1, figsize=(14, 8), sharex=True, constrained_layout=True)
for ax, returns, label in zip(axs, (weekly_usd, weekly_krw), ("USD", "KRW"), strict=True):
    ax.plot(returns["SPX"].rolling(52, min_periods=40).corr(returns["LTT"]),
            label="SPY × TLT", color="#2563eb", linewidth=1.6)
    ax.plot(returns["SPX"].rolling(52, min_periods=40).corr(returns["GOLD"]),
            label="SPY × 금", color="#d79518", linewidth=1.4)
    ax.axhline(0, color="#475569", linewidth=0.8)
    for episode, (start, end) in episodes.items():
        ax.axvspan(pd.Timestamp(start, tz="Asia/Seoul"),
                   pd.Timestamp(end, tz="Asia/Seoul"), color="#e2e8f0", alpha=0.65)
        if label == "USD":
            midpoint = pd.Timestamp(start, tz="Asia/Seoul") + (
                pd.Timestamp(end, tz="Asia/Seoul") - pd.Timestamp(start, tz="Asia/Seoul")
            ) / 2
            ax.text(midpoint, 0.89, episode, ha="center", va="top",
                    rotation=90 if episode == "코로나 충격" else 0,
                    fontsize=8, color="#475569")
    ax.set_ylim(-1, 1)
    ax.set_ylabel(f"{label} 상관계수")
    ax.grid(alpha=0.16)
    ax.legend(loc="lower left", ncol=2)
axs[0].set_title("주식–장기국채의 역상관은 고정된 법칙이 아니다 | 52주 이동 상관",
                 fontsize=16, fontweight="bold", pad=13)
axs[-1].set_xlabel("한국 시각의 관측 주간 (토요일 종료)")
fig.savefig(OUT / "02_rolling_correlation.png", dpi=170)
plt.close(fig)

rates = yields.set_index("date")["20 Yr"]
rates.index = kst_closes(pd.DatetimeIndex(rates.index))
weekly_rates = rates.resample("W-SAT").last().ffill()
equity_stress = ((1 + weekly_usd["SPX"]).rolling(13).apply(np.prod, raw=True) - 1).shift(1) < -0.10
rate_shock = weekly_rates.diff(13).shift(1).reindex(weekly_usd.index).ffill() >= 0.5
regimes = pd.Series("일반", index=weekly_usd.index)
regimes.loc[equity_stress] = "주식 급락"
regimes.loc[rate_shock] = "금리 급등"
regimes.loc[equity_stress & rate_shock] = "동시 충격"

rows = []
for name in ("일반", "주식 급락", "금리 급등", "동시 충격"):
    mask = regimes == name
    for basis, returns in (("USD", weekly_usd), ("KRW", weekly_krw)):
        x = returns.loc[mask]
        rows.append({
            "regime": name, "basis": basis, "weeks": len(x),
            "spx_ltt": x["SPX"].corr(x["LTT"]),
            "spx_gold": x["SPX"].corr(x["GOLD"]),
            "spx_ndx": x["SPX"].corr(x["NDX"]),
        })
summary = pd.DataFrame(rows)
summary.to_csv(OUT / "regime_correlations.csv", index=False, encoding="utf-8-sig")

fig, axs = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
for ax, basis in zip(axs, ("USD", "KRW"), strict=True):
    subset = summary[summary["basis"] == basis]
    x = np.arange(len(subset))
    for offset, col, color, label in [
        (-0.16, "spx_ltt", "#2563eb", "SPY × TLT"),
        (0.16, "spx_gold", "#d79518", "SPY × 금"),
    ]:
        ax.bar(x + offset, subset[col], 0.31, color=color, label=label)
    ax.set_xticks(x, [f"{name}\n{weeks}주" for name, weeks in
                      zip(subset["regime"], subset["weeks"], strict=True)])
    ax.set_ylim(-0.8, 0.8)
    ax.axhline(0, color="#334155", linewidth=0.8)
    ax.grid(axis="y", alpha=0.17)
    ax.set_title(f"{basis} 기준", fontweight="bold")
    ax.legend(loc="lower left")
axs[0].set_ylabel("주간 상관계수")
fig.suptitle("금리 급등 주간에는 국채의 주식 헤지 효과가 약해질 수 있다",
             fontsize=16, fontweight="bold")
fig.subplots_adjust(left=0.07, right=0.98, bottom=0.24, top=0.85, wspace=0.06)
fig.text(0.5, 0.06,
         "전주까지 13주 SPY 수익률 < -10% / 20년 금리 변화 ≥ +0.5%p | 동시 충격 6주는 해석 제외",
         ha="center", fontsize=9, color="#475569")
fig.savefig(OUT / "03_regime_correlation.png", dpi=170)
plt.close(fig)

episode_rows = []
for name, (start, end) in episodes.items():
    for basis, returns in (("USD", weekly_usd), ("KRW", weekly_krw)):
        window = returns.loc[start:end]
        episode_rows.append({
            "episode": name, "basis": basis, "weeks": len(window),
            "spx_ltt": window["SPX"].corr(window["LTT"]),
            "spx_gold": window["SPX"].corr(window["GOLD"]),
            "spx_ndx": window["SPX"].corr(window["NDX"]),
            "spx_total": np.prod((1 + window["SPX"]).to_numpy(dtype=float)) - 1,
            "ltt_total": np.prod((1 + window["LTT"]).to_numpy(dtype=float)) - 1,
            "gold_total": np.prod((1 + window["GOLD"]).to_numpy(dtype=float)) - 1,
        })
episode_table = pd.DataFrame(episode_rows)
episode_table.to_csv(OUT / "episode_correlations.csv", index=False, encoding="utf-8-sig")

fig, axs = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
for ax, basis in zip(axs, ("USD", "KRW"), strict=True):
    subset = episode_table[episode_table["basis"] == basis].set_index("episode")
    values = subset[["spx_ltt", "spx_gold", "spx_ndx"]]
    im = ax.imshow(values, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
    ax.set_xticks(range(3), ["SPY × TLT", "SPY × 금", "SPY × QQQ"])
    ax.set_yticks(range(len(values)), [f"{i} ({n}주)" for i, n in
                                     zip(values.index, subset["weeks"], strict=True)])
    ax.set_title(f"{basis} 기준", fontweight="bold")
    for (row, col), value in np.ndenumerate(values.to_numpy()):
        ax.text(col, row, f"{value:+.2f}", ha="center", va="center",
                color="white" if abs(value) > 0.58 else "#172a3a")
    fig.colorbar(im, ax=ax, shrink=0.72, label="상관계수")
fig.suptitle("위기마다 '안전자산'의 동행 방향은 달랐다 | 주간 수익률",
             fontsize=16, fontweight="bold")
fig.savefig(OUT / "04_episode_correlation.png", dpi=170)
plt.close(fig)

print("KST:", weekly_usd.index.min(), "to", weekly_usd.index.max(),
      "| weeks:", len(weekly_usd))
print("\nRegimes:\n", summary.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
print("\nEpisodes:\n", episode_table.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
print("\nOutput:", OUT)
