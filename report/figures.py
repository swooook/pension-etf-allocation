"""보고서용 그림: 절대 모멘텀의 단기채권 비중과 KODEX 200 비중."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import backtest as bt
from momentum import absolute_momentum

px = bt.load_prices(final_test=True)
w = absolute_momentum(px).loc["2018-12":"2026-10"] * 100
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10})
fig, ax = plt.subplots(figsize=(9, 3.1))
ax.step(w.index, w[bt.CASH], where="post", color="#257de0", lw=2)
ax.axvline(pd.Timestamp("2024-12-31"), color="#666666", lw=1)
ax.text(pd.Timestamp("2025-01-31"), 104, "최종 시험 구간", color="#191919", va="bottom")
ax.text(pd.Timestamp("2022-12-15"), 104, "2022년 11월 말 100%", color="#191919", ha="center", va="bottom")
ax.set_ylim(0, 112)
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_title("절대 모멘텀의 단기채권 비중 (%, 월말 기준)", loc="left", fontsize=11, color="#191919")
ax.grid(axis="y", color="#e7e7e7", lw=.8)
ax.set_axisbelow(True)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.spines["bottom"].set_color("#c2c2c2")
ax.tick_params(colors="#666666", length=0)
fig.tight_layout()
fig.savefig(ROOT / "report" / "cash_share.png", dpi=170, facecolor="white")
print(w[bt.CASH].loc["2019-12":"2020-12"].round(0).tolist())
print("2022", w[bt.CASH].loc["2021-12":"2023-06"].round(0).tolist())
print("K200=0:", [d.strftime("%y-%m") for d in w.index[w["069500"] < 1e-9]])
