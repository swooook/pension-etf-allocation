"""전략 비교 그래프: 위는 투자금 배수, 아래는 고점 대비 하락률."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def compare(net, start, colors, title, path, gap=.055):
    wealth = (1 + net).cumprod()
    wealth = pd.concat([pd.DataFrame(1.0, index=[start], columns=wealth.columns), wealth])
    dd = (wealth / wealth.cummax() - 1) * 100
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10})
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 6.6), sharex=True, height_ratios=[2, 1])
    for k in wealth:
        a.plot(wealth.index, wealth[k], color=colors[k], lw=2, label=k)
        b.plot(dd.index, dd[k], color=colors[k], lw=2)
    last = -9
    for k, v in wealth.iloc[-1].sort_values().items():
        last = max(v, last + gap)
        a.annotate(f"{k} {v:.2f}배", (wealth.index[-1], last), xytext=(8, 0),
                   textcoords="offset points", va="center", color="#191919")
    a.set_title(title, loc="left", color="#191919", fontsize=11)
    b.set_title("고점 대비 하락률 (%)", loc="left", color="#191919", fontsize=11)
    a.legend(frameon=False, loc="upper left", labelcolor="#666666")
    for ax in (a, b):
        ax.grid(axis="y", color="#e7e7e7", lw=.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c2c2c2")
        ax.tick_params(colors="#666666", length=0)
    fig.subplots_adjust(left=.07, right=.76, top=.93, bottom=.06, hspace=.2)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
