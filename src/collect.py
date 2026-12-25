"""ETF 11종의 일별 가격을 네이버·야후에서 받아 월말 가격으로 정리하고 대조한다.

실행: .venv\\Scripts\\python.exe src\\collect.py
"""
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
END = "2026-12-24"  # 마지막 수집 기준일(12월은 아직 끝나지 않은 달)

ETFS = [  # 코드, 이름, 묶음, 구분
    ("069500", "KODEX 200", "핵심", "위험"),
    ("133690", "TIGER 미국나스닥100", "핵심", "위험"),
    ("114260", "KODEX 국고채3년", "핵심", "안전"),
    ("148070", "KIWOOM 국고채10년", "핵심", "안전"),
    ("136340", "RISE 중기우량회사채", "핵심", "안전"),
    ("153130", "KODEX 단기채권", "핵심", "안전"),
    ("192090", "TIGER 차이나CSI300", "확장", "위험"),
    ("241180", "TIGER 일본니케이225", "확장", "위험"),
    ("329200", "TIGER 리츠부동산인프라", "확장", "위험"),
    ("360750", "TIGER 미국S&P500", "확장", "위험"),
    ("411060", "ACE KRX금현물", "확장", "위험"),
]
HEADERS = {"User-Agent": "Mozilla/5.0"}


def get(url, params):
    r = requests.get(url, params=params, headers=HEADERS, timeout=30)
    r.raise_for_status()
    return r


def naver(code):
    text = get(
        "https://api.finance.naver.com/siseJson.naver",
        dict(symbol=code, requestType=1, startTime="20000101",
             endTime=END.replace("-", ""), timeframe="day"),
    ).text
    rows = re.findall(r'\["(\d{8})",\s*[\d.]+,\s*[\d.]+,\s*[\d.]+,\s*([\d.]+)', text)
    s = pd.Series({pd.Timestamp(d): float(c) for d, c in rows}, name="naver")
    return s[s > 0].sort_index()


def yahoo(code):
    res = get(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{code}.KS",
        dict(period1=946684800, period2=1798000000, interval="1d", events="div,split"),
    ).json()["chart"]["result"][0]
    idx = (pd.to_datetime(res["timestamp"], unit="s", utc=True)
           .tz_convert("Asia/Seoul").tz_localize(None).normalize())
    df = pd.DataFrame({
        "yahoo_close": res["indicators"]["quote"][0]["close"],
        "yahoo_adj": res["indicators"]["adjclose"][0]["adjclose"],
    }, index=idx)
    df = df[~df.index.duplicated(keep="last")].loc[:END]
    divs = res.get("events", {}).get("dividends", {}).values()
    div = pd.Series({
        pd.Timestamp(d["date"], unit="s", tz="UTC").tz_convert("Asia/Seoul")
        .tz_localize(None).normalize(): d["amount"] for d in divs
    }, name="dividend", dtype=float)
    return df.join(div)


def fetch(etf):
    code = etf[0]
    df = pd.concat([naver(code), yahoo(code)], axis=1, sort=True)
    df.index.name = "date"
    df.to_csv(RAW / f"{code}.csv", encoding="utf-8-sig")
    return code, df


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        data = dict(pool.map(fetch, ETFS))

    naver_m, yahoo_m, report = {}, {}, []
    for code, name, group, kind in ETFS:
        df = data[code]
        n = df["naver"].dropna().resample("ME").last()
        y = df["yahoo_adj"].dropna().resample("ME").last()
        naver_m[code], yahoo_m[code] = n, y
        gap = (n.pct_change(fill_method=None) - y.pct_change(fill_method=None)).abs().dropna() * 100
        report.append({
            "code": code, "name": name, "group": group, "kind": kind,
            "first_day": df["naver"].first_valid_index().date(),
            "last_day": df["naver"].last_valid_index().date(),
            "months": n.notna().sum(), "missing_months": n.isna().sum(),
            "monthly_return_gap_median_pct": round(gap.median(), 3),
            "monthly_return_gap_max_pct": round(gap.max(), 2),
            "gap_max_month": gap.idxmax().strftime("%Y-%m"),
            "months_gap_over_0.5pct": int((gap > 0.5).sum()),
        })

    pd.DataFrame(naver_m).to_csv(ROOT / "data" / "monthly_naver.csv", encoding="utf-8-sig")
    pd.DataFrame(yahoo_m).to_csv(ROOT / "data" / "monthly_yahoo.csv", encoding="utf-8-sig")
    rep = pd.DataFrame(report)
    rep.to_csv(ROOT / "data" / "quality_report.csv", index=False, encoding="utf-8-sig")
    print(rep.drop(columns=["group", "kind"]).to_string(index=False))


if __name__ == "__main__":
    main()
