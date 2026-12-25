"""월 1회 리밸런싱 백테스트 공통 코드.

약속
- 월말 t의 정보로 비중을 정하고, t+1월 수익률을 얻는다.
- 비용 = 매수·매도 금액 합계 x 편도 비용률. 첫 매수 비용도 포함한다.
- 2025-01 이후는 최종 시험 구간이라 load_prices()가 기본으로 잘라 낸다.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEV_END = "2024-12-31"
FINAL_END = "2026-11-30"  # 2026-12는 끝나지 않은 달
RISK_CAP = 0.70
MIN_HISTORY = 12  # 월 수익률이 12개 쌓인 ETF만 후보
CASH = "153130"  # KODEX 단기채권: 샤프비율의 무위험 수익률 대용

NAMES = {
    "069500": "KODEX 200", "133690": "나스닥100", "114260": "국고채3년",
    "148070": "국고채10년", "136340": "회사채", "153130": "단기채권",
    "192090": "차이나CSI300", "241180": "니케이225", "329200": "리츠",
    "360750": "S&P500", "411060": "금현물",
}
SAFE = ["114260", "148070", "136340", "153130"]
RISKY = [c for c in NAMES if c not in SAFE]


def load_prices(final_test=False):
    """월말 가격. final_test=True는 전략을 모두 확정한 뒤 한 번만 쓴다."""
    px = pd.read_csv(ROOT / "data" / "monthly_naver.csv", index_col=0, parse_dates=True)
    return px.loc[: FINAL_END if final_test else DEV_END, list(NAMES)]


def eligible(prices):
    """월말마다 살 수 있는 ETF 표시: 그때까지 월 수익률이 12개 이상."""
    return prices.pct_change(fill_method=None).notna().cumsum() >= MIN_HISTORY


def equal_weight(prices, exclude=()):
    ok = eligible(prices).copy()
    ok[list(exclude)] = False
    return ok.div(ok.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)


def fixed_weight(prices, target):
    w = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    for code, share in target.items():
        w[code] = share
    ready = eligible(prices)[list(target)].all(axis=1)
    return w.where(ready, 0.0)


def run(prices, weights, cost=0.001, start=None, end=None):
    """start~end는 수익률을 얻는 달. 반환: 순수익률·총수익률·거래대금 비율."""
    rets = prices.pct_change(fill_method=None)
    months = rets.loc[start:end].index
    held = pd.Series(0.0, index=prices.columns)  # 리밸런싱 직전 비중
    rows = []
    for m in months:
        t = prices.index[prices.index.get_loc(m) - 1]
        w = weights.loc[t]
        if not np.isclose(w.sum(), 1.0):
            raise ValueError(f"{t.date()} 비중 합계 {w.sum():.4f}")
        if w[RISKY].sum() > RISK_CAP + 1e-9:
            raise ValueError(f"{t.date()} 위험자산 {w[RISKY].sum():.1%} > 70%")
        r = rets.loc[m]
        if r[w > 0].isna().any():
            raise ValueError(f"{m.date()} 보유 ETF의 수익률이 없음")
        r = r.fillna(0.0)
        traded = (w - held).abs().sum()
        gross = float((w * r).sum())
        rows.append((m, (1 - traded * cost) * (1 + gross) - 1, gross, traded))
        held = w * (1 + r) / (1 + gross)
    return pd.DataFrame(rows, columns=["month", "net", "gross", "traded"]).set_index("month")


def metrics(result, cash):
    net = result["net"]
    excess = net - cash.reindex(net.index)
    wealth = pd.concat([pd.Series([1.0]), (1 + net).cumprod()])
    years = len(net) / 12
    return {
        "연수익률": wealth.iloc[-1] ** (1 / years) - 1,
        "연변동성": net.std(ddof=1) * np.sqrt(12),
        "샤프비율": excess.mean() / excess.std(ddof=1) * np.sqrt(12),
        "최대낙폭": (wealth / wealth.cummax() - 1).min(),
        # 첫 매수를 뺀 매수·매도 합계의 절반을 연 단위로 환산
        "연회전율": result["traded"].iloc[1:].mean() / 2 * 12,
        "개월": len(net),
    }
