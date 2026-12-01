"""Charts for the multi-indicator routing report (reads only research/routing_multi/*.csv).

Usage: uv run python scripts/plot_routing_multi.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "research" / "routing_multi"
plt.rcParams.update({"font.family": ["Noto Sans CJK KR", "DejaVu Sans"], "axes.unicode_minus": False,
                     "figure.facecolor": "#f8fafc", "axes.facecolor": "#ffffff",
                     "savefig.facecolor": "#f8fafc", "font.size": 10})
BLOCKS = [("disc", "발견 1985–1999"), ("valA", "검증 A 2000–2012"), ("valB", "검증 B 2013–2025")]

screen = pd.read_csv(OUT / "indicator_screen.csv").set_index("indicator")
fig, axes = plt.subplots(1, 3, figsize=(15, 6), sharey=True, constrained_layout=True)
y = np.arange(len(screen))
for ax, (key, title) in zip(axes, BLOCKS, strict=True):
    freq = 100 * (screen[f"{key}_brier"] / screen[f"{key}_brier_freq"] - 1)
    trend = 100 * (screen[f"{key}_brier"] / screen[f"{key}_brier_trend"] - 1)
    ax.barh(y + 0.2, freq, 0.38, color="#2563eb", label="사건 빈도 대비")
    ax.barh(y - 0.2, trend, 0.38, color="#d97706", label="200일 추세 대비")
    ax.axvline(0, color="#334155", linewidth=0.9)
    ax.set_title(f"{title} · 사건 {int(screen[f'{key}_events'].iloc[0])}개월", fontweight="bold")
    ax.set_xlabel("Brier 변화율 (%, 음수 = 더 나은 예측)")
    ax.grid(axis="x", alpha=0.18)
axes[0].set_yticks(y, screen.index)
axes[0].invert_yaxis()
axes[1].legend(loc="lower right")
fig.suptitle("세 구간 모두에서 두 기준선을 이긴 지표는 없었다 · 사건: 63거래일 안 나스닥 −15% 낙폭",
             fontsize=14, fontweight="bold")
fig.savefig(OUT / "01_indicator_screen.png", dpi=160)
plt.close(fig)

corr = pd.read_csv(OUT / "indicator_correlation_1985_1999.csv", index_col=0)
fig, ax = plt.subplots(figsize=(9, 7.5), constrained_layout=True)
im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
ax.set_yticks(range(len(corr)), corr.index)
for (r, c), v in np.ndenumerate(corr.to_numpy()):
    ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=8,
            color="white" if abs(v) > 0.6 else "#172a3a")
fig.colorbar(im, ax=ax, shrink=0.8, label="스피어만 상관 (1985–1999 월말)")
ax.set_title("지표끼리는 대부분 독립적이다 · |상관| ≥ 0.7은 낙폭과 200일 추세 한 쌍", fontweight="bold")
fig.savefig(OUT / "02_indicator_correlation.png", dpi=160)
plt.close(fig)
print("wrote", OUT / "01_indicator_screen.png", OUT / "02_indicator_correlation.png")
