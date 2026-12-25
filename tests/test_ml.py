"""머신러닝 전략 검증. 실행: .venv\\Scripts\\python.exe tests\\test_ml.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
import backtest as bt
from baselines import WALK
from ml import GRID, build_panel, predict, to_weights
from test_backtest import by_shares
from volweight import load_daily

px, daily = bt.load_prices(), load_daily()
panel, names = build_panel(px, daily)

# 맞힐 값과 재료를 몇 개 골라 손으로 다시 계산
for t, c in [("2018-06-30", "069500"), ("2021-09-30", "360750"), ("2023-03-31", "148070")]:
    t = pd.Timestamp(t)
    i = px.index.get_loc(t)
    d = daily[c][(daily.index > px.index[i - 12]) & (daily.index <= t)].dropna()
    v = d.pct_change().std() * np.sqrt(21)
    k = px[bt.CASH]
    y = (px[c].iloc[i + 1] / px[c].iloc[i] - k.iloc[i + 1] / k.iloc[i]) / v
    m = (px[c].iloc[i] / px[c].iloc[i - 12] - k.iloc[i] / k.iloc[i - 12]) / (v * np.sqrt(12))
    assert np.allclose(panel.loc[(t, c), ["y", "mom12"]].astype(float), [y, m])
print("재료·맞힐 값 별도 계산 일치")

rng, cut = np.random.default_rng(3), "2021-12-31"
bp, bd = px.copy(), daily.copy()
for x in (bp, bd):
    f = x.index > cut
    x.loc[f] *= rng.uniform(.5, 2, x.loc[f].shape)
bad, _ = build_panel(bp, bd)
for kind in GRID:
    w = to_weights(px, predict(panel, names, kind)[0])
    assert np.allclose(w.sum(axis=1), 1) and w[bt.RISKY].sum(axis=1).max() <= bt.RISK_CAP
    a = bt.run(px, w, .001, *WALK)["net"].to_numpy()
    assert np.abs(a - by_shares(px, w, .001, *WALK)).max() < 1e-12
    v = to_weights(bp, predict(bad, names, kind)[0])
    pd.testing.assert_frame_equal(w.loc[:cut], v.loc[:cut])
    assert not w.loc["2022":].equals(v.loc["2022":])
    print(f"{kind}: 비중·한도·수익률 통과, 미래 정보 유입 없음")
