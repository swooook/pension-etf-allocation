"""비교 기준 백테스트. 2024-12까지만 쓰며 2025년 이후는 보지 않는다."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import backtest as bt

FULL = ("2013-03", "2024-12")    # 핵심 6종이 모두 12개월 이력을 갖춘 뒤
WALK = ("2019-01", "2024-12")    # 5년 학습을 확보한 뒤 전략과 비교할 평가 구간
OUT = bt.ROOT / "results"


def main():
    px = bt.load_prices()
    cash = px[bt.CASH].pct_change()
    base = {
        "동일비중": bt.equal_weight(px),
        "주식 60·채권 40": bt.fixed_weight(px, {"069500": .3, "133690": .3, "148070": .4}),
    }
    no_ndx = {
        "동일비중 (나스닥100 제외)": bt.equal_weight(px, exclude=["133690"]),
        "주식 60·채권 40 (나스닥100 제외)": bt.fixed_weight(px, {"069500": .6, "148070": .4}),
    }

    rows, runs = [], {}
    for name, w in {**base, **no_ndx}.items():
        for label, (s, e) in {"전체": FULL, "평가": WALK}.items():
            for cost in (0.0005, 0.001, 0.002):
                r = bt.run(px, w, cost, s, e)
                rows.append({"전략": name, "구간": label, "편도비용": cost, **bt.metrics(r, cash)})
                if cost == 0.001 and label == "전체":
                    runs[name] = r["net"]
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "baseline_metrics.csv", index=False, encoding="utf-8-sig")
    net = pd.DataFrame(runs)
    net.to_csv(OUT / "baseline_monthly_returns.csv", encoding="utf-8-sig")

    show = table[table["편도비용"] == 0.001].drop(columns="편도비용")
    print(show.round(4).to_string(index=False))
    print("\n비용 민감도(평가 구간 연수익률)")
    print(table[table["구간"] == "평가"].pivot(index="전략", columns="편도비용", values="연수익률").round(5))
    print("\n연도별 수익률")
    print(((1 + net[list(base)]).groupby(net.index.year).prod() - 1).round(4))
    cash_m = cash.loc[WALK[0]:WALK[1]]
    print("\n평가 구간 단기채권 연수익률", round((1 + cash_m).prod() ** (12 / len(cash_m)) - 1, 4))

    wealth = (1 + net[list(base)]).cumprod()
    start = px.index[px.index.get_loc(wealth.index[0]) - 1]
    wealth = pd.concat([pd.DataFrame(1.0, index=[start], columns=wealth.columns), wealth])
    dd = (wealth / wealth.cummax() - 1) * 100
    for c in dd:
        low = dd[c].idxmin()
        print(f"{c}: 최대 낙폭 {dd[c].min():.1f}% ({wealth[c].loc[:low].idxmax():%Y-%m} → {low:%Y-%m})")

    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10})
    ink, sub, grid = "#191919", "#666666", "#e7e7e7"
    colors = dict(zip(base, ("#257de0", "#f47230")))
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 6.6), sharex=True, height_ratios=[2, 1])
    for c in base:
        a.plot(wealth.index, wealth[c], color=colors[c], lw=2, label=c)
        b.plot(dd.index, dd[c], color=colors[c], lw=2)
        a.annotate(f"{c} {wealth[c].iloc[-1]:.2f}배", (wealth.index[-1], wealth[c].iloc[-1]),
                   xytext=(8, 0), textcoords="offset points", va="center", color=ink)
    a.set_title("투자금 1이 얼마가 됐나 (비용 편도 0.1% 차감)", loc="left", color=ink, fontsize=11)
    b.set_title("고점 대비 하락률 (%)", loc="left", color=ink, fontsize=11)
    a.legend(frameon=False, loc="upper left", labelcolor=sub)
    for ax in (a, b):
        ax.grid(axis="y", color=grid, lw=.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c2c2c2")
        ax.tick_params(colors=sub, length=0)
    fig.subplots_adjust(left=.07, right=.79, top=.93, bottom=.06, hspace=.2)
    fig.savefig(OUT / "baseline.png", dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
