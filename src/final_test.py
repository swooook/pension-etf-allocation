"""최종 시험: 2025-01 ~ 2026-11. 확정한 절대 모멘텀(12개월)만 채점한다."""
import numpy as np
import pandas as pd

import backtest as bt
from baselines import OUT
from charts import compare
from momentum import MAIN, absolute_momentum, bootstrap_gap

SPAN = ("2025-01", "2026-11")
MIX = "주식 60·채권 40"


def by_money(px, w, cost):
    """run()과 별개로 금액만 추적하는 검산."""
    v = np.zeros(px.shape[1])
    total, out = 1.0, []
    for m in px.loc[SPAN[0]:SPAN[1]].index:
        i = px.index.get_loc(m)
        goal = w.iloc[i - 1].to_numpy() * total
        fee = np.abs(goal - v).sum() * cost
        v = w.iloc[i - 1].to_numpy() * (total - fee) * (px.iloc[i] / px.iloc[i - 1]).to_numpy()
        out.append(v.sum() / total - 1)
        total = v.sum()
    return np.array(out)


def main():
    px, dev = bt.load_prices(final_test=True), bt.load_prices()
    assert px.index[-1] == pd.Timestamp("2026-11-30") and len(px.loc[SPAN[0]:SPAN[1]]) == 23
    w = absolute_momentum(px)
    pd.testing.assert_frame_equal(w.loc[:bt.DEV_END], absolute_momentum(dev), check_freq=False)
    cash = px[bt.CASH].pct_change()
    plans = {MAIN: w, "동일비중": bt.equal_weight(px),
             MIX: bt.fixed_weight(px, {"069500": .3, "133690": .3, "148070": .4})}
    extra = {"동일비중 (나스닥100 제외)": bt.equal_weight(px, ["133690"]),
             MIX + " (나스닥100 제외)": bt.fixed_weight(px, {"069500": .6, "148070": .4})}
    rows, net = [], {}
    for name, plan in {**plans, **extra}.items():
        for cost in (.0005, .001, .002):
            r = bt.run(px, plan, cost, *SPAN)
            assert np.abs(r["net"].to_numpy() - by_money(px, plan, cost)).max() < 1e-12
            rows.append({"전략": name, "편도비용": cost, **bt.metrics(r, cash)})
            if cost == .001:
                net[name] = r["net"]
    table, net = pd.DataFrame(rows), pd.DataFrame(net)
    table.to_csv(OUT / "final_metrics.csv", index=False, encoding="utf-8-sig")
    net.to_csv(OUT / "final_monthly_returns.csv", encoding="utf-8-sig")
    w.loc["2024-12":].to_csv(OUT / "final_weights.csv", encoding="utf-8-sig")
    main_t = table[table["편도비용"] == .001].drop(columns="편도비용").set_index("전략")
    print(main_t.round(4).to_string())
    s, d = main_t["샤프비율"], main_t["최대낙폭"]
    print("\n기준 1a 샤프 > 동일비중:", bool(s[MAIN] > s["동일비중"]))
    print("기준 1b 샤프 > 60/40:", bool(s[MAIN] > s[MIX]))
    print("기준 2 최대 낙폭 < 60/40:", bool(d[MAIN] > d[MIX]))
    print("\n샤프(비용별)\n", table.pivot(index="전략", columns="편도비용", values="샤프비율").round(3))
    c = cash.reindex(net.index).to_numpy()
    for other in ("동일비중", MIX):
        g, q, _ = bootstrap_gap(net[MAIN].to_numpy(), net[other].to_numpy(), c)
        print(f"샤프 차이 vs {other}: {g:+.2f}, 90% 구간 [{q[0]:+.2f}, {q[1]:+.2f}]")
    print("\n월별(%)\n", (net[list(plans)] * 100).round(1).set_axis(net.index.strftime("%Y-%m")).to_string())
    print("\n연도별\n", ((1 + net).groupby(net.index.year).prod() - 1).round(4).to_string())
    print("\nETF 수익률\n", (px.loc["2026-11"].iloc[0] / px.loc["2024-12"].iloc[0] - 1).rename(bt.NAMES).round(3).to_string())
    used = w.loc["2024-12":"2026-10"]
    print("\n비중(%)\n", (used * 100).rename(columns=bt.NAMES).round(0).astype(int).set_axis(used.index.strftime("%Y-%m")).to_string())
    print("단기채권 연수익률", round((1 + cash.loc[SPAN[0]:SPAN[1]]).prod() ** (12 / 23) - 1, 4))
    compare(net[list(plans)], px.loc["2024-12"].index[0],
            {MAIN: "#00b894", "동일비중": "#257de0", MIX: "#f47230"},
            "투자금 1이 얼마가 됐나 (최종 시험 2025-01~2026-11, 비용 편도 0.1% 차감)", OUT / "final.png")


if __name__ == "__main__":
    main()
