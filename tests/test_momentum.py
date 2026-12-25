"""절대 모멘텀 규칙 검증. 실행: .venv\\Scripts\\python.exe tests\\test_momentum.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
import backtest as bt
from momentum import absolute_momentum
from test_backtest import by_shares

px = bt.load_prices()
w = absolute_momentum(px)
live = w.loc["2013-02":]
assert np.allclose(live.sum(axis=1), 1) and (live >= -1e-12).all().all()
assert live[bt.RISKY].sum(axis=1).max() <= bt.RISK_CAP

# 규칙을 풀어 쓴 별도 계산과 비교
for t in live.index:
    i = px.index.get_loc(t)
    names = [c for c in px if px[c].iloc[: i + 1].notna().sum() >= 13]
    cash_r = px[bt.CASH].iloc[i] / px[bt.CASH].iloc[i - 12]
    want = dict.fromkeys(px.columns, 0.0)
    for c in names:
        win = c != bt.CASH and px[c].iloc[i] / px[c].iloc[i - 12] > cash_r
        want[c if win else bt.CASH] += 1 / len(names)
    assert np.allclose(w.loc[t], pd.Series(want)), t
print("규칙 별도 계산 일치:", len(live), "개월")

a = bt.run(px, w, .001, "2013-03", "2024-12")["net"].to_numpy()
assert np.abs(a - by_shares(px, w, .001, "2013-03", "2024-12")).max() < 1e-12
print("수익률 별도 계산 일치")

bad = px.copy()
f = bad.index > "2020-12-31"
bad.loc[f] *= np.random.default_rng(1).uniform(.5, 2, bad.loc[f].shape)
pd.testing.assert_frame_equal(w.loc[:"2020-12"], absolute_momentum(bad).loc[:"2020-12"])
print("미래 정보 유입 없음")
