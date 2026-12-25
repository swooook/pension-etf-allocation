"""백테스트 계산 검증. 실행: .venv\\Scripts\\python.exe tests\\test_backtest.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import backtest as bt


def by_shares(prices, weights, cost, start, end):
    """run()과 다른 방식: 좌수와 원화 금액으로 직접 사고판다."""
    money, shares = 1e8, {c: 0.0 for c in prices.columns}
    value = [money]
    for m in prices.loc[start:end].index:
        t = prices.index[prices.index.get_loc(m) - 1]
        p, w = prices.loc[t], weights.loc[t]
        fee = 0.0
        for c in prices.columns:
            now = shares[c] * p[c] if shares[c] else 0.0
            fee += abs(money * w[c] - now) * cost
        left = money - fee
        shares = {c: (left * w[c] / p[c] if w[c] > 0 else 0.0) for c in prices.columns}
        q = prices.loc[m]
        money = sum(n * q[c] for c, n in shares.items() if n)
        value.append(money)
    return np.array(value[1:]) / np.array(value[:-1]) - 1


def main():
    px = bt.load_prices()
    assert px.index.max() == pd.Timestamp("2024-12-31"), "시험 구간이 섞임"

    s, e = "2013-03", "2024-12"
    for name, w in {
        "동일비중": bt.equal_weight(px),
        "60/40": bt.fixed_weight(px, {"069500": .3, "133690": .3, "148070": .4}),
    }.items():
        a = bt.run(px, w, 0.001, s, e)["net"].to_numpy()
        b = by_shares(px, w, 0.001, s, e)
        assert np.abs(a - b).max() < 1e-12, name
        print(f"{name}: 두 계산의 최대 차이 {np.abs(a - b).max():.1e}")

    # 손으로 계산할 수 있는 예: 50/50, +10%/-10%, 비용 1%
    idx = pd.date_range("2020-01-31", periods=3, freq="ME")
    toy = pd.DataFrame(100.0, index=idx, columns=px.columns)
    toy.loc[idx[1], ["069500", "114260"]] = [110.0, 90.0]
    toy.loc[idx[2], ["069500", "114260"]] = [110.0, 90.0]
    tw = pd.DataFrame(0.0, index=idx, columns=px.columns)
    tw[["069500", "114260"]] = 0.5
    r = bt.run(toy, tw, 0.01, idx[1], idx[2])
    assert np.allclose(r["net"], [-0.01, -0.001])  # 첫 달 1.0 매수, 둘째 달 0.1 거래
    print("손 계산 예시 일치")

    # 미래 가격을 바꿔도 과거 비중과 수익률은 그대로여야 한다
    cut = pd.Timestamp("2020-12-31")
    bad = px.copy()
    bad.loc[bad.index > cut] *= np.random.default_rng(0).uniform(.5, 2, bad.loc[bad.index > cut].shape)
    x = bt.run(px, bt.equal_weight(px), 0.001, s, "2020-12")
    y = bt.run(bad, bt.equal_weight(bad), 0.001, s, "2020-12")
    pd.testing.assert_frame_equal(x, y)
    print("미래 정보 유입 없음")

    # 상장 후 월 수익률 12개가 쌓이기 전에는 담지 않는다
    ew = bt.equal_weight(px)
    for c in px.columns:
        first_buy, first_px = ew.index[ew[c] > 0][0], px[c].first_valid_index()
        n = px.index.get_loc(first_buy) - px.index.get_loc(first_px)
        assert n == 12, c
    print("상장 후 12개월 규칙 통과 / 위험자산 최대", f"{ew[bt.RISKY].sum(axis=1).loc['2013-02':].max():.1%}")

    # 70%를 넘으면 멈춰야 한다
    try:
        bt.run(px, bt.fixed_weight(px, {"069500": .8, "148070": .2}), 0.001, s, e)
    except ValueError:
        print("위험자산 한도 검사 작동")
    else:
        raise AssertionError("한도 초과를 놓침")


if __name__ == "__main__":
    main()
