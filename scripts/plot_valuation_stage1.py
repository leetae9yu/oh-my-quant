"""Charts for the valuation Stage 1 report (reads only research/valuation/*.csv).

Usage: uv run python scripts/plot_valuation_stage1.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "research" / "valuation"
plt.rcParams.update({"font.family": ["Noto Sans CJK KR", "DejaVu Sans"], "axes.unicode_minus": False,
                     "figure.facecolor": "#f8fafc", "axes.facecolor": "#ffffff",
                     "savefig.facecolor": "#f8fafc", "font.size": 10})
LABEL = {"P1_log_cape": "P1 log CAPE", "P2_top500_ep": "P2 상위500 E/P", "P3_erp": "P3 주식위험프리미엄"}
TARGET = {"excess_return": "초과수익", "drawdown": "12개월 최대낙폭"}

series = pd.read_csv(OUT / "stage1_monthly_series.csv", parse_dates=["month_end"]).set_index("month_end")
table = pd.read_csv(OUT / "stage1_predictability.csv")

fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, constrained_layout=True)
for ax, (col, label) in zip(axes, [("P1_log_cape", "CAPE (로그 해제)"), ("P2_top500_ep", "상위500 E/P (%)"),
                                   ("P3_erp", "주식위험프리미엄 (%p)")], strict=True):
    s = series[col].loc["1972":]
    s = s.transform(np.exp) if col == "P1_log_cape" else 100 * s
    ax.plot(s.index, s, color="#2563eb", linewidth=1.3)
    ax.axvspan(pd.Timestamp("1972-01-01"), pd.Timestamp("1999-12-31"), color="#e2e8f0", alpha=0.6)
    ax.set_ylabel(label)
    ax.grid(alpha=0.18)
axes[0].text(pd.Timestamp("1985-06-30"), axes[0].get_ylim()[1] * 0.9, "발견 구간 1972–1999",
             ha="center", color="#475569", fontsize=9)
axes[0].set_title("밸류에이션은 크게 움직였지만, 그 움직임이 이후 수익을 미리 알려주지는 못했다",
                  fontsize=14, fontweight="bold", pad=10)
axes[-1].set_xlabel("월말 (발표 지연 반영 후 그 시점에 알 수 있던 값)")
fig.savefig(OUT / "01_valuation_series.png", dpi=160)
plt.close(fig)

tested = table.loc[table["status"] == "tested"].copy()
tested["name"] = [f"{LABEL[p]} · {TARGET[t]} {h}개월" for p, t, h in
                  zip(tested["predictor"], tested["target"], tested["horizon_m"], strict=True)]
tested = tested.iloc[::-1]
fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), sharey=True, constrained_layout=True)
y = np.arange(len(tested))
axes[0].barh(y, tested["disc_t_nw"], color=["#16a34a" if ok else "#94a3b8" for ok in tested["sign_ok"]])
for bound in (-1.96, 1.96):
    axes[0].axvline(bound, color="#dc2626", linestyle="--", linewidth=0.9)
axes[0].set_yticks(y, tested["name"])
axes[0].set_xlabel("발견 구간 Newey-West t값 (녹색 = 이론 부호)")
axes[0].set_title("발견 구간 1972–1999: 유의한 검정 0개", fontweight="bold")
axes[0].grid(axis="x", alpha=0.18)
width = 0.38
axes[1].barh(y + width / 2, 100 * tested["val_etf_usd_oos_r2"], width, color="#2563eb", label="USD (SPY)")
axes[1].barh(y - width / 2, 100 * tested["val_etf_krw_oos_r2"], width, color="#d97706", label="KRW (SPY)")
axes[1].axvline(0, color="#334155", linewidth=0.9)
axes[1].set_xlabel("검증 구간 2000–2025 표본 밖 R² (%, 0보다 커야 과거 평균보다 나음)")
axes[1].set_title("검증 구간: 모든 예측이 과거 평균보다 나빴다", fontweight="bold")
axes[1].legend(loc="lower left")
axes[1].grid(axis="x", alpha=0.18)
fig.suptitle("사전 등록한 12개 검정 중 통과 0개", fontsize=15, fontweight="bold")
fig.savefig(OUT / "02_stage1_tests.png", dpi=160)
plt.close(fig)
print("wrote", OUT / "01_valuation_series.png", OUT / "02_stage1_tests.png")
