"""전략 3: 머신러닝(릿지, LightGBM). 2024-12까지만 쓴다.

규칙(결과를 보기 전에 정함)
- 맞힐 값: 다음 달 수익률 - 단기채권 수익률. ETF마다 흔들림이 달라 12개월 변동성으로 나눈다.
- 재료: 1·3·6·12개월 초과수익률(변동성으로 나눔), 12개월 변동성, 최근 3개월/12개월 변동성 비율,
  12개월 고점 대비 하락률, 위험자산 여부, 같은 달 후보들의 평균 12개월 모멘텀.
- 학습: 평가 연도 직전 5년. 그중 마지막 12개월로 설정값을 고르고 5년 전체로 다시 학습한다.
- 비중: 절대 모멘텀과 같은 틀. 예측이 0보다 큰 ETF만 1/N 자리를 유지하고 나머지는 단기채권.
- 채택: 평가 구간 샤프비율이 절대 모멘텀보다 높을 때만.
"""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import backtest as bt
from baselines import OUT, WALK
from charts import compare
from momentum import MAIN as MOM
from momentum import absolute_momentum, bootstrap_gap
from volweight import load_daily, trailing_vol

YEARS = range(2019, 2025)
GRID = {
    "릿지": [dict(alpha=a) for a in (1, 10, 100, 1000)],
    "LightGBM": [dict(n_estimators=n) for n in (25, 50, 100, 200)],
}


def make_model(kind, params):
    if kind == "릿지":
        return make_pipeline(StandardScaler(), Ridge(**params))
    return LGBMRegressor(num_leaves=4, learning_rate=.05, min_child_samples=30, reg_lambda=1.0,
                         random_state=0, n_jobs=2, deterministic=True, force_row_wise=True,
                         verbose=-1, **params)


def build_panel(px, daily):
    ok = bt.eligible(px).drop(columns=bt.CASH)
    codes = ok.columns
    vol = trailing_vol(daily, px.index)[codes] * np.sqrt(21)
    feats = {}
    for n in (1, 3, 6, 12):
        past = px / px.shift(n) - 1
        feats[f"mom{n}"] = past[codes].sub(past[bt.CASH], axis=0) / (vol * np.sqrt(n))
    feats["vol12"] = vol
    feats["vol_ratio"] = trailing_vol(daily, px.index, 3)[codes] * np.sqrt(21) / vol
    feats["drawdown"] = (px / px.rolling(13, min_periods=13).max() - 1)[codes] / vol
    feats["risky"] = pd.DataFrame({c: float(c in bt.RISKY) for c in codes}, index=px.index)
    mean12 = feats["mom12"].where(ok).mean(axis=1)
    feats["market_mom"] = pd.DataFrame({c: mean12 for c in codes})
    r = px.pct_change(fill_method=None)
    y = r[codes].sub(r[bt.CASH], axis=0).shift(-1) / vol
    panel = pd.concat({k: v.where(ok).stack(future_stack=True) for k, v in feats.items()}, axis=1)
    panel["y"] = y.where(ok).stack(future_stack=True)
    panel.index.names = ["signal", "code"]
    names = list(feats)
    return panel.dropna(subset=names), names


def predict(panel, names, kind, window=5):
    """평가 연도마다 다시 학습한 예측값. window=None이면 과거 전체를 쓴다."""
    signal = panel.index.get_level_values("signal")
    label_month = signal + pd.offsets.MonthEnd(1)
    preds, chosen = [], {}
    for year in YEARS:
        first = pd.Timestamp(year - window, 1, 1) if window else pd.Timestamp.min
        train = panel[(label_month >= first) & (label_month < pd.Timestamp(year, 1, 1))]
        train = train.dropna(subset=["y"])
        when = train.index.get_level_values("signal") + pd.offsets.MonthEnd(1)
        assert when.max() < pd.Timestamp(year, 1, 1)
        old = when.year < year - 1
        errors = []
        for p in GRID[kind]:
            m = make_model(kind, p).fit(train.loc[old, names], train.loc[old, "y"])
            errors.append(((m.predict(train.loc[~old, names]) - train.loc[~old, "y"]) ** 2).mean())
        chosen[year] = GRID[kind][int(np.argmin(errors))]
        model = make_model(kind, chosen[year]).fit(train[names], train["y"])
        test = panel[label_month.year == year]
        preds.append(pd.Series(model.predict(test[names]), index=test.index))
    return pd.concat(preds).unstack("code"), chosen


def to_weights(px, pred):
    slot = bt.equal_weight(px).loc[pred.index]
    keep = pred.reindex(columns=px.columns) > 0
    w = slot.where(keep, 0.0)
    w[bt.CASH] = 1 - w.drop(columns=bt.CASH).sum(axis=1)
    return w


def main():
    px, daily = bt.load_prices(), load_daily()
    cash = px[bt.CASH].pct_change()
    panel, names = build_panel(px, daily)
    print("학습 표본(월x ETF):", {y: int(((panel.index.get_level_values(0) + pd.offsets.MonthEnd(1)).year.isin(range(y - 5, y))).sum()) for y in (2019, 2024)})
    plans = {MOM: absolute_momentum(px), "동일비중": bt.equal_weight(px),
             "주식 60·채권 40": bt.fixed_weight(px, {"069500": .3, "133690": .3, "148070": .4})}
    for kind in GRID:
        pred, chosen = predict(panel, names, kind)
        plans[kind] = to_weights(px, pred)
        y = panel["y"].unstack().reindex_like(pred)
        mask = y.notna() & pred.notna()
        a, p = y.to_numpy()[mask], pred.to_numpy()[mask]
        ic = pred.where(mask).corrwith(y.where(mask), axis=1, method="spearman").mean()
        print(f"{kind}: 설정 {[list(v.values())[0] for v in chosen.values()]}, 0 예측 대비 R2 {1 - ((a - p) ** 2).sum() / (a ** 2).sum():+.3f}, "
              f"월별 순위상관 {ic:+.3f}, 부호 적중 {((a > 0) == (p > 0)).mean():.1%} (항상 오른다고 볼 때 {(a > 0).mean():.1%}), 유지 비율 {(p > 0).mean():.0%}")
    rows, net = [], {}
    for name, w in plans.items():
        for cost in (.0005, .001, .002):
            r = bt.run(px, w, cost, *WALK)
            rows.append({"전략": name, "편도비용": cost, **bt.metrics(r, cash)})
            if cost == .001:
                net[name] = r["net"]
    table, net = pd.DataFrame(rows), pd.DataFrame(net)
    table.to_csv(OUT / "ml_metrics.csv", index=False, encoding="utf-8-sig")
    net.to_csv(OUT / "ml_monthly_returns.csv", encoding="utf-8-sig")
    print("\n", table[table["편도비용"] == .001].drop(columns="편도비용").round(4).to_string(index=False))
    print("\n샤프(비용별)\n", table.pivot(index="전략", columns="편도비용", values="샤프비율").round(3))
    print("\n연도별\n", ((1 + net).groupby(net.index.year).prod() - 1).round(4).to_string())
    c = cash.reindex(net.index).to_numpy()
    for kind in GRID:
        for other in (MOM, "동일비중"):
            g, q, p = bootstrap_gap(net[kind].to_numpy(), net[other].to_numpy(), c)
            print(f"{kind} - {other}: 샤프 {g:+.2f}, 90% 구간 [{q[0]:+.2f}, {q[1]:+.2f}]")
        print(kind, "평균 위험자산", round(plans[kind][bt.RISKY].sum(axis=1).mean(), 3), "단기채권", round(plans[kind][bt.CASH].mean(), 3))
    print("\n참고: 과거 전체로 학습(고르는 데 쓰지 않음)")
    for kind in GRID:
        m = bt.metrics(bt.run(px, to_weights(px, predict(panel, names, kind, None)[0]), .001, *WALK), cash)
        print(kind, {k: round(float(v), 4) for k, v in m.items()})
    colors = {MOM: "#00b894", "동일비중": "#257de0", "릿지": "#ee7fac", "LightGBM": "#f2a600"}
    show = net[list(colors)]
    start = px.index[px.index.get_loc(net.index[0]) - 1]
    compare(show, start, colors, "투자금 1이 얼마가 됐나 (2019~2024년, 비용 편도 0.1% 차감)", OUT / "ml.png", gap=.045)


if __name__ == "__main__":
    main()
