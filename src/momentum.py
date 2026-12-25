"""전략 1: 절대 모멘텀. 2024-12까지만 쓴다.

규칙(결과를 보기 전에 정함)
1. 후보 ETF N개에 1/N씩 자리를 준다(동일비중과 같은 출발점).
2. 월말에 최근 12개월 수익률이 단기채권보다 높은 ETF만 자기 자리를 유지한다.
3. 나머지 자리는 모두 단기채권으로 옮긴다.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import backtest as bt
from baselines import FULL, OUT, WALK

MAIN = "절대 모멘텀"


def absolute_momentum(prices, lookback=12):
    slot = bt.equal_weight(prices)
    past = prices / prices.shift(lookback) - 1
    keep = past.gt(past[bt.CASH], axis=0)
    w = slot.where(keep, 0.0)
    w[bt.CASH] = slot.sum(axis=1) - w.drop(columns=bt.CASH).sum(axis=1)
    return w


def sharpe(x):
    return x.mean(0) / x.std(0, ddof=1) * np.sqrt(12)


def bootstrap_gap(a, b, cash, block=6, n=10000, seed=0):
    """샤프비율 차이(a-b)의 90% 구간. 6개월 묶음을 원형으로 다시 뽑는다."""
    x = np.column_stack([a - cash, b - cash])
    T = len(x)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, T, (n, int(np.ceil(T / block))))
    idx = ((starts[..., None] + np.arange(block)) % T).reshape(n, -1)[:, :T]
    gaps = np.array([np.subtract(*sharpe(x[i])) for i in idx])
    return np.subtract(*sharpe(x)), np.quantile(gaps, [.05, .95]), (gaps > 0).mean()


def main():
    px = bt.load_prices()
    cash = px[bt.CASH].pct_change()
    w = absolute_momentum(px)
    plans = {
        MAIN: w,
        "동일비중": bt.equal_weight(px),
        "주식 60·채권 40": bt.fixed_weight(px, {"069500": .3, "133690": .3, "148070": .4}),
    }
    rows, net, walk = [], {}, {}
    for name, plan in plans.items():
        for label, (s, e) in {"전체": FULL, "평가": WALK}.items():
            for cost in (0.0005, 0.001, 0.002):
                r = bt.run(px, plan, cost, s, e)
                rows.append({"전략": name, "구간": label, "편도비용": cost, **bt.metrics(r, cash)})
                if cost == 0.001:
                    (net if label == "전체" else walk)[name] = r["net"]
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "momentum_metrics.csv", index=False, encoding="utf-8-sig")
    net, walk = pd.DataFrame(net), pd.DataFrame(walk)
    net.to_csv(OUT / "momentum_monthly_returns.csv", encoding="utf-8-sig")
    w.to_csv(OUT / "momentum_weights.csv", encoding="utf-8-sig")

    print(table[table["편도비용"] == .001].drop(columns="편도비용").round(4).to_string(index=False))
    print("\n비용별(평가)\n", table[(table["구간"] == "평가") & (table["전략"] == MAIN)][["편도비용", "연수익률", "샤프비율"]].round(4).to_string(index=False))
    print("\n연도별\n", ((1 + net).groupby(net.index.year).prod() - 1).round(4))
    c = cash.reindex(walk.index).to_numpy()
    for other in list(plans)[1:]:
        g, q, p = bootstrap_gap(walk[MAIN].to_numpy(), walk[other].to_numpy(), c)
        print(f"샤프 차이 vs {other}: {g:+.2f}, 90% 구간 [{q[0]:+.2f}, {q[1]:+.2f}], 0보다 큰 비율 {p:.0%}")

    print("\n참고: 관찰 기간을 바꾼 결과(고르는 데 쓰지 않음)")
    for lb in (6, 9, 12):
        m = bt.metrics(bt.run(px, absolute_momentum(px, lb), .001, *WALK), cash)
        print(lb, {k: round(v, 4) for k, v in m.items()})

    used = w.loc["2018-12":"2024-11"]
    print("\n평가 구간 평균 비중\n", used.mean().rename(bt.NAMES).round(3).to_string())
    print("위험자산 비중 평균/최소/최대", used[bt.RISKY].sum(axis=1).agg(["mean", "min", "max"]).round(3).tolist())
    y22 = w.loc["2021-12":"2022-11"]
    print("2022년 단기채권 비중", y22[bt.CASH].round(2).tolist())

    wealth = (1 + walk).cumprod()
    first = px.index[px.index.get_loc(wealth.index[0]) - 1]
    wealth = pd.concat([pd.DataFrame(1.0, index=[first], columns=wealth.columns), wealth])
    dd = (wealth / wealth.cummax() - 1) * 100
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10})
    colors = {"동일비중": "#257de0", "주식 60·채권 40": "#f47230", MAIN: "#00b894"}
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 6.6), sharex=True, height_ratios=[2, 1])
    for k in wealth:
        a.plot(wealth.index, wealth[k], color=colors[k], lw=2, label=k)
        b.plot(dd.index, dd[k], color=colors[k], lw=2)
    ends, last = wealth.iloc[-1].sort_values(), -9
    for k, v in ends.items():
        y = max(v, last + .055)
        a.annotate(f"{k} {v:.2f}배", (wealth.index[-1], y), xytext=(8, 0), textcoords="offset points", va="center", color="#191919")
        last = y
    a.set_title("투자금 1이 얼마가 됐나 (2019~2024년, 비용 편도 0.1% 차감)", loc="left", color="#191919", fontsize=11)
    b.set_title("고점 대비 하락률 (%)", loc="left", color="#191919", fontsize=11)
    a.legend(frameon=False, loc="upper left", labelcolor="#666666")
    for ax in (a, b):
        ax.grid(axis="y", color="#e7e7e7", lw=.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c2c2c2")
        ax.tick_params(colors="#666666", length=0)
    fig.subplots_adjust(left=.07, right=.79, top=.93, bottom=.06, hspace=.2)
    fig.savefig(OUT / "momentum.png", dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
