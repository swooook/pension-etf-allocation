"""변동성 비중 규칙 검증. 실행: .venv\\Scripts\\python.exe tests\\test_volweight.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
import backtest as bt
from momentum import absolute_momentum
from test_backtest import by_shares
from volweight import load_daily, momentum_vol

px, daily = bt.load_prices(), load_daily()
assert daily.index.max() <= pd.Timestamp("2024-12-31"), "시험 구간이 섞임"
w, base = momentum_vol(px, daily), absolute_momentum(px)
live = w.loc["2013-02":]
assert np.allclose(live.sum(axis=1), 1) and (live >= 0).all().all()
assert np.allclose(live[bt.CASH], base.loc[live.index, bt.CASH])
assert live[bt.RISKY].sum(axis=1).max() <= bt.RISK_CAP
print("비중 합계·단기채권·70% 한도 통과, 위험자산 최대", f"{live[bt.RISKY].sum(axis=1).max():.1%}")

for t in live.index:  # 풀어 쓴 별도 계산
    names = [c for c in px if c != bt.CASH and base.at[t, c] > 0]
    lo = pd.Timestamp(t.year - 1, t.month, 1) + pd.offsets.MonthEnd(0)
    inv = {}
    for c in names:
        p = daily[c][(daily.index > lo) & (daily.index <= t)].dropna().to_numpy()
        inv[c] = 1 / np.std(p[1:] / p[:-1] - 1, ddof=1)
    for c in names:
        want = inv[c] / sum(inv.values()) * (1 - base.at[t, bt.CASH])
        assert abs(want - w.at[t, c]) < 1e-12, (t, c)
print("규칙 별도 계산 일치:", len(live), "개월")

a = bt.run(px, w, .001, "2013-03", "2024-12")["net"].to_numpy()
assert np.abs(a - by_shares(px, w, .001, "2013-03", "2024-12")).max() < 1e-12
print("수익률 별도 계산 일치")

rng, cut = np.random.default_rng(2), "2020-12-31"
bp, bd = px.copy(), daily.copy()
for x in (bp, bd):
    f = x.index > cut
    x.loc[f] *= rng.uniform(.5, 2, x.loc[f].shape)
pd.testing.assert_frame_equal(w.loc[:cut], momentum_vol(bp, bd).loc[:cut])
print("미래 정보 유입 없음")
