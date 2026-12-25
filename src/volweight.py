"""전략 2: 절대 모멘텀 + 변동성 비중. 2024-12까지만 쓴다.

규칙(결과를 보기 전에 정함)
1. 전략 1과 똑같이 절대 모멘텀으로 담을 ETF와 단기채권 비중을 정한다.
2. 담기로 한 ETF의 합계 비중은 그대로 두고, 그 안에서 1/변동성에 비례해 나눈다.
   변동성은 최근 12개월 일별 수익률의 표준편차다.
단기채권은 변동성이 거의 0이라 1/변동성 계산에 넣으면 비중을 독차지하므로 뺀다.
"""
import numpy as np
import pandas as pd

import backtest as bt
from baselines import FULL, OUT, WALK
from charts import compare
from momentum import MAIN as MOM
from momentum import absolute_momentum, bootstrap_gap

MAIN = "모멘텀+변동성"


def load_daily():
    px = pd.concat({c: pd.read_csv(bt.ROOT / "data" / "raw" / f"{c}.csv", index_col=0,
                                   parse_dates=True)["naver"] for c in bt.NAMES}, axis=1, sort=True)
    return px.loc[: bt.DEV_END]


def trailing_vol(daily, month_ends, months=12):
    out = {}
    for t in month_ends:
        past = daily.loc[(daily.index > t - pd.offsets.MonthEnd(months)) & (daily.index <= t)]
        out[t] = past.apply(lambda s: s.dropna().pct_change().std())
    return pd.DataFrame(out).T


def momentum_vol(prices, daily, months=12):
    base = absolute_momentum(prices)
    picked = base.drop(columns=bt.CASH)
    inv = (1 / trailing_vol(daily, prices.index, months)).drop(columns=bt.CASH).where(picked > 0)
    share = inv.div(inv.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    w = share.mul(picked.sum(axis=1), axis=0)
    w[bt.CASH] = base[bt.CASH]
    return w[prices.columns]


def cash_mix(prices, cash, goal):
    """변동성이 goal이 되도록 동일비중에 단기채권을 섞는다."""
    ew = bt.equal_weight(prices)

    def mix(share):
        w = ew * share
        w[bt.CASH] += (1 - share) * ew.sum(axis=1)
        return bt.metrics(bt.run(prices, w, .001, *WALK), cash)
    lo, hi = 0.0, 1.0
    for _ in range(20):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mix(mid)["연변동성"] < goal else (lo, mid)
    return lo, mix(lo)


def main():
    px, daily = bt.load_prices(), load_daily()
    cash = px[bt.CASH].pct_change()
    w = momentum_vol(px, daily)
    plans = {
        MAIN: w, MOM: absolute_momentum(px), "동일비중": bt.equal_weight(px),
        "주식 60·채권 40": bt.fixed_weight(px, {"069500": .3, "133690": .3, "148070": .4}),
    }
    rows, walk, full = [], {}, {}
    for name, plan in plans.items():
        for label, (s, e) in {"전체": FULL, "평가": WALK}.items():
            for cost in (0.0005, 0.001, 0.002):
                r = bt.run(px, plan, cost, s, e)
                rows.append({"전략": name, "구간": label, "편도비용": cost, **bt.metrics(r, cash)})
                if cost == .001:
                    (full if label == "전체" else walk)[name] = r["net"]
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "volweight_metrics.csv", index=False, encoding="utf-8-sig")
    walk, full = pd.DataFrame(walk), pd.DataFrame(full)
    full.to_csv(OUT / "volweight_monthly_returns.csv", encoding="utf-8-sig")
    w.to_csv(OUT / "volweight_weights.csv", encoding="utf-8-sig")
    print(table[table["편도비용"] == .001].drop(columns="편도비용").round(4).to_string(index=False))
    print("\n비용별(평가)\n", table[(table["구간"] == "평가") & (table["전략"] == MAIN)][["편도비용", "연수익률", "샤프비율"]].round(4).to_string(index=False))
    print("\n연도별\n", ((1 + full).groupby(full.index.year).prod() - 1).round(4))
    c = cash.reindex(walk.index).to_numpy()
    for other in list(plans)[1:]:
        g, q, p = bootstrap_gap(walk[MAIN].to_numpy(), walk[other].to_numpy(), c)
        print(f"샤프 차이 vs {other}: {g:+.2f}, 90% 구간 [{q[0]:+.2f}, {q[1]:+.2f}], 0보다 큰 비율 {p:.0%}")
    share, m = cash_mix(px, cash, bt.metrics(bt.run(px, w, .001, *WALK), cash)["연변동성"])
    print(f"\n같은 변동성: 동일비중 {share:.1%} + 단기채권 {1 - share:.1%}", {k: round(float(v), 4) for k, v in m.items()})
    print("\n참고: 변동성 기간을 바꾼 결과(고르는 데 쓰지 않음)")
    for n in (3, 6):
        m = bt.metrics(bt.run(px, momentum_vol(px, daily, n), .001, *WALK), cash)
        print(n, {k: round(float(v), 4) for k, v in m.items()})
    avg = pd.DataFrame({k: v.loc["2018-12":"2024-11"].mean() for k, v in list(plans.items())[:2]})
    print("\n평가 구간 평균 비중\n", avg.rename(bt.NAMES).round(3).to_string())
    print("위험자산 평균", avg.loc[bt.RISKY].sum().round(3).to_dict())

    colors = {"동일비중": "#257de0", "주식 60·채권 40": "#f47230", MOM: "#00b894", MAIN: "#f2a600"}
    start = px.index[px.index.get_loc(walk.index[0]) - 1]
    compare(walk, start, colors, "투자금 1이 얼마가 됐나 (2019~2024년, 비용 편도 0.1% 차감)", OUT / "volweight.png")


if __name__ == "__main__":
    main()
