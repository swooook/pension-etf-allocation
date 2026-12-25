"""결과 CSV에서 숫자를 읽어 보고서 HTML과 PDF를 만든다. 실행: .venv\\Scripts\\python.exe report\\build.py"""
import subprocess
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
MOM, EW, MIX = "절대 모멘텀", "동일비중", "주식 60·채권 40"


def read(name, **where):
    t = pd.read_csv(RES / name)
    t = t[t["편도비용"] == .001]
    for k, v in where.items():
        t = t[t[k] == v]
    return t.set_index("전략")


dev = pd.concat([read("volweight_metrics.csv", 구간="평가"), read("ml_metrics.csv").loc[["릿지", "LightGBM"]]])
fin = read("final_metrics.csv")
base = read("baseline_metrics.csv", 구간="평가")


def table(t, order, bold):
    rows = ""
    for k in order:
        r = t.loc[k]
        cells = "".join(f"<td>{x}</td>" for x in (
            f"{r['연수익률']:.1%}", f"{r['연변동성']:.1%}", f"{r['샤프비율']:.2f}", f"{r['최대낙폭']:.1%}", f"{r['연회전율']:.0%}"))
        rows += f"<tr{' class=hl' if k == bold else ''}><th>{k}</th>{cells}</tr>"
    return ("<table><thead><tr><th></th><th>연수익률</th><th>연변동성</th><th>샤프비율</th><th>최대 낙폭</th>"
            f"<th>연회전율</th></tr></thead><tbody>{rows}</tbody></table>")


S = lambda t, k: f"{t.loc[k, '샤프비율']:.2f}"
D = lambda t, k: f"{t.loc[k, '최대낙폭']:.1%}"
R = lambda t, k: f"{t.loc[k, '연수익률']:.1%}"

TRIALS = [("절대 모멘텀 12개월", "1.10", "최종 시험으로 보냄"), ("절대 모멘텀 9개월", "0.94", "민감도 확인"),
          ("절대 모멘텀 6개월", "0.63", "민감도 확인"), ("모멘텀+변동성, 변동성 12개월", "0.44", "기각"),
          ("모멘텀+변동성, 변동성 6개월", "0.44", "민감도 확인"), ("모멘텀+변동성, 변동성 3개월", "0.52", "민감도 확인"),
          ("릿지, 직전 5년 학습", "0.78", "기각"), ("LightGBM, 직전 5년 학습", "0.69", "기각"),
          ("릿지, 과거 전체 학습", "0.93", "민감도 확인"), ("LightGBM, 과거 전체 학습", "0.79", "민감도 확인")]
trials = "".join(f"<tr><td>{i}</td><td>{n}</td><td>{v}</td><td>{u}</td></tr>" for i, (n, v, u) in enumerate(TRIALS, 1))

html = f"""<!doctype html><html lang="ko"><meta charset="utf-8"><title>연금계좌용 국내 ETF 자산배분 전략 검증</title><style>
@page{{size:A4;margin:17mm 18mm 16mm}}
body{{font:10.2pt/1.62 "Malgun Gothic",sans-serif;color:#191919;margin:0;word-break:keep-all}}
h1{{font-size:19pt;line-height:1.3;margin:0 0 4px}} h2{{font-size:13pt;margin:20px 0 6px;break-after:avoid}}
h3{{font-size:10.8pt;margin:12px 0 3px;break-after:avoid}} p{{margin:0 0 8px}} ul,ol{{margin:0 0 8px;padding-left:18px}} li{{margin-bottom:3px}}
.by{{color:#666;margin-bottom:14px}} .sum{{border:1px solid #c2c2c2;padding:10px 14px;margin:0 0 12px}} .sum p:last-child{{margin:0}}
table{{border-collapse:collapse;width:100%;margin:6px 0 4px;font-size:9.4pt;break-inside:avoid}}
th,td{{border-bottom:1px solid #ddd;padding:4px 7px;text-align:right;font-weight:400}} thead th{{border-bottom:1.5px solid #191919;color:#555}}
tbody th,table.t td,table.t th{{text-align:left}} table.t td{{vertical-align:top}} .hl th,.hl td{{font-weight:700;background:#f3f6fb}}
figure{{margin:8px 0 10px;break-inside:avoid}} img{{width:100%;display:block}} img.w{{width:80%;margin:0 auto}} table.s td:first-child,table.s td:last-child{{white-space:nowrap}} .cap{{color:#666;font-size:8.8pt;margin:2px 0 10px}}
a{{color:#1b64be;text-decoration:none}}</style>
<h1>연금계좌용 국내 ETF 자산배분 전략 검증</h1>
<div class="by">swooook · 2026년 12월 · 개인 프로젝트</div>
<div class="sum"><p><b>질문.</b> 퇴직연금(DC·IRP) 투자 규정을 지키면서, 거래비용을 빼고도 단순 배분보다 나은 월 1회 리밸런싱 전략이 있는가?</p>
<p><b>답.</b> 찾지 못했다. 네 전략 가운데 절대 모멘텀만 2019~2024년 비교를 통과했지만, 미리 떼어 둔 2025~2026년 시험에서 샤프비율이 {S(fin, MOM)}로 동일비중({S(fin, EW)})과 주식 60·채권 40({S(fin, MIX)})에 못 미쳐 기각했다.</p>
<p><b>알게 된 것.</b> 절대 모멘텀은 길게 이어지는 하락에서 손실을 줄였다. 급락에는 늦었고, 그 뒤의 반등도 늦게 따라갔다.</p></div>

<h2>1. 왜 이 문제인가</h2>
<p>퇴직연금은 오래 굴리는 돈이고, 일반 계좌와 다른 규정이 붙는다. 해외 자료의 자산배분 전략은 선물이나 주식 100%를 전제로 하는 경우가 있어 그대로 옮길 수 없다. 그래서 국내 퇴직연금 계좌에서 실제로 담을 수 있는 상품과 한도 안에서만 전략을 비교했다.</p>
<table class="t"><thead><tr><th>규정 (2026년 12월 확인)</th><th>모델에 적용한 방식</th></tr></thead><tbody>
<tr><td>주식·리츠·금현물 등 위험자산은 적립금의 70%까지</td><td>리밸런싱할 때마다 70% 이하인지 검사</td></tr>
<tr><td>채권형 ETF는 100%까지 가능</td><td>한도 없음</td></tr>
<tr><td>선물·레버리지·인버스 ETF는 투자 불가</td><td>후보에서 제외</td></tr></tbody></table>
<p class="cap">정부는 2026년 10월 IRP 한도의 단계적 완화 방침을 발표했으나 폭과 시기는 정해지지 않았다.</p>

<h2>2. 데이터</h2>
<p>국내 상장 ETF 11종의 분배금 반영 월말 가격을 썼다. 핵심 6종은 2012년 2월부터 함께 쓸 수 있고, 나머지 5종은 상장 후 12개월이 지난 시점부터 후보에 넣었다.</p>
<table class="t"><thead><tr><th>구분</th><th>ETF</th></tr></thead><tbody>
<tr><td>위험자산 7종</td><td>KODEX 200, TIGER 미국나스닥100, TIGER 미국S&amp;P500, TIGER 일본니케이225, TIGER 차이나CSI300, TIGER 리츠부동산인프라, ACE KRX금현물</td></tr>
<tr><td>채권 4종</td><td>KODEX 국고채3년, KIWOOM 국고채10년, RISE 중기우량회사채, KODEX 단기채권</td></tr></tbody></table>
<p>네이버와 야후 가격을 대조하니 일부 날짜에서 수익률이 1%p 넘게 달랐다. 해당 날짜를 확인해 보니 야후에 분배금이 빠진 것으로 판단돼 네이버를 기준으로 삼았다. KODEX 200이 하루에 24.2% 오른 2026년 7월 31일은 오류가 아닌지 지수와 다른 ETF로 확인했다.</p>

<h2>3. 비교 방법</h2>
<ul><li><b>거래:</b> 월말에 비중을 정하고 다음 달 수익률을 얻는다. 비용은 매수·매도 금액의 0.1%로 가정했다.</li>
<li><b>비교 기준:</b> 후보 ETF를 똑같이 나눈 동일비중, 그리고 주식 60·채권 40(KODEX 200 30%, 나스닥100 30%, 국고채10년 40%).</li>
<li><b>구간 분리:</b> 2019~2024년으로 전략을 고르고, 2025년 1월~2026년 11월은 마지막에 한 번만 채점했다. 전략, 합격 기준, 코드의 지문을 실행 전에 기록했다.</li>
<li><b>합격 기준:</b> 샤프비율이 두 비교 기준보다 모두 높고, 최대 낙폭이 주식 60·채권 40보다 작을 것.</li>
<li><b>계산 검증:</b> 수익률을 다른 방식으로 다시 계산해 일치함을 확인했고, 미래 가격을 바꿔도 과거 비중이 변하지 않는지 시험했다.</li></ul>

<h2>4. 전략 비교 (2019~2024년)</h2>
<p>네 전략 모두 규칙을 정한 뒤에 결과를 봤다. 담지 않는 자리는 단기채권에 둔다.</p>
<ul><li><b>절대 모멘텀:</b> 최근 12개월 수익률이 단기채권보다 높은 ETF만 같은 비중으로 담는다.</li>
<li><b>모멘텀+변동성:</b> 위에서 고른 ETF를 덜 흔들리는 순서로 더 많이 담는다.</li>
<li><b>릿지, LightGBM:</b> 과거 5년으로 학습해 다음 달 초과수익이 0보다 크다고 예측한 ETF만 담는다.</li></ul>
{table(dev, [MOM, "모멘텀+변동성", "릿지", "LightGBM", EW, MIX], MOM)}
<p class="cap">편도 비용 0.1% 차감. 샤프비율의 무위험 수익률은 KODEX 단기채권 수익률.</p>
<figure><img class="w" src="../results/momentum.png" alt="2019~2024년 절대 모멘텀과 비교 기준의 누적 성과와 낙폭"></figure>
<h3>절대 모멘텀만 남은 이유</h3>
<p>최대 낙폭이 {D(dev, MOM)}로 동일비중({D(dev, EW)})의 절반 이하였다. 동일비중에 단기채권을 섞어 변동성을 똑같이 맞춰도 최대 낙폭은 -9.5%여서, 단순히 위험을 줄인 효과만은 아니었다. 다만 근거는 약했다. 동일비중과의 샤프비율 차이는 0.06에 그쳤고, 관찰 기간을 9개월이나 6개월로 바꾸면 샤프비율이 0.94와 0.63으로 떨어졌다.</p>
<h3>나머지를 기각한 이유</h3>
<ul><li><b>변동성 비중은 채권 쏠림을 만들었다.</b> 위험자산 비중이 평균 39%에서 15%로 줄어 연수익률이 {R(dev, "모멘텀+변동성")}에 그쳤다.</li>
<li><b>머신러닝은 예측력이 없었다.</b> 방향을 맞힌 비율이 릿지 52.0%, LightGBM 50.4%로, 늘 오른다고 답할 때(54.4%)보다 낮았다. 한 번 학습에 쓴 표본이 367~501개로 적었다.</li></ul>

<h2>5. 최종 시험 (2025년 1월~2026년 11월)</h2>
{table(fin, [MOM, EW, MIX], MOM)}
<table class="t"><thead><tr><th>합격 기준</th><th>결과</th></tr></thead><tbody>
<tr><td>샤프비율이 동일비중보다 높을 것</td><td><b>미달</b> ({S(fin, MOM)} &lt; {S(fin, EW)})</td></tr>
<tr><td>샤프비율이 주식 60·채권 40보다 높을 것</td><td><b>미달</b> ({S(fin, MOM)} &lt; {S(fin, MIX)})</td></tr>
<tr><td>최대 낙폭이 주식 60·채권 40보다 작을 것</td><td>통과 ({D(fin, MOM)}, 비교 기준 {D(fin, MIX)})</td></tr></tbody></table>
<p>세 조건 중 두 개를 넘지 못해 기각했다. 다만 동일비중과의 샤프비율 차이는 -0.02로 작고, 부트스트랩 90% 구간(-0.53 ~ +0.17)이 0을 포함한다. 절대 모멘텀이 더 나쁘다는 증거가 아니라, <b>더 낫다는 증거가 없다</b>는 뜻이다.</p>
<figure><img class="w" src="../results/final.png" alt="최종 시험 구간의 누적 성과와 낙폭"></figure>

<h2>6. 언제 통하고 언제 안 통했나</h2>
<figure><img src="cash_share.png" alt="절대 모멘텀의 단기채권 비중 변화"></figure>
<table class="t s"><thead><tr><th>시장 상황</th><th>절대 모멘텀의 반응</th><th>수익률 (동일비중)</th></tr></thead><tbody>
<tr><td>길게 이어진 하락<br>2022년</td><td>단기채권을 40%에서 100%까지 늘려 손실을 줄였다</td><td>연간 -4.6% (-13.6%)</td></tr>
<tr><td>갑작스러운 급락<br>2026년 7월</td><td>12개월 수익률이 여전히 높아 비중을 줄이지 못했다</td><td>7월 -6.6% (-6.6%)</td></tr>
<tr><td>급락 뒤 빠른 반등<br>2020년 4월</td><td>직전 급락으로 단기채권을 50%까지 늘려 반등을 놓쳤다</td><td>4월 +1.7% (+4.5%)</td></tr>
<tr><td>하락 뒤 강한 상승<br>2025년 상반기</td><td>2024년 11월 말부터 2025년 5월 말까지 KODEX 200을 담지 않았다</td><td>연간 +16.9% (+21.8%)</td></tr></tbody></table>
<p>12개월이라는 긴 관찰 기간이 원인이다. 하락이 여러 달 이어져야 신호가 바뀌므로 긴 하락장에서는 도움이 되지만, 한두 달 안에 끝나는 변화에는 늦기 쉽다. 다만 사례가 몇 번뿐이라 일반 법칙으로 보기는 이르다.</p>

<h2>7. 결론과 한계</h2>
<p>이 후보와 규정 안에서는 동일비중이라는 단순한 방법을 바꿀 근거를 찾지 못했다. 연금 투자자가 낙폭을 줄이고 싶다면, 복잡한 신호를 쓰기 전에 단기채권 비중을 직접 조절하는 방법과 먼저 비교해야 한다. 2019~2024년에는 동일비중 72%와 단기채권 28%를 섞은 단순한 조합이 연 7.3%, 최대 낙폭 -9.5%로 절대 모멘텀(연 {R(dev, MOM)}, {D(dev, MOM)})에 가까운 수익률을 냈다.</p>
<ul><li><b>시험 기간이 짧다.</b> 23개월 결과로는 동일비중과 절대 모멘텀 중 어느 쪽이 나은지 통계적으로 가릴 수 없다.</li>
<li><b>후보를 고를 때 이미 결과를 알고 있었다.</b> 나스닥100을 빼면 2019~2024년 연수익률이 동일비중은 {R(base, EW)}에서 {R(base, EW + " (나스닥100 제외)")}로, 주식 60·채권 40은 {R(base, MIX)}에서 {R(base, MIX + " (나스닥100 제외)")}로 낮아진다.</li>
<li><b>시험 구간 가격을 일부 미리 봤다.</b> 데이터 오류를 점검하면서 2026년 7월 KODEX 200의 급등을 알았다. 전략 성과는 계산하지 않았고 규칙을 정하는 데 쓰지 않았다.</li>
<li><b>주식 60·채권 40의 시험 성과는 특수했다.</b> 시험 구간에 KODEX 200이 163% 올랐다.</li>
<li><b>전략을 여러 번 시도했다.</b> 민감도 확인을 포함해 10가지를 돌렸으므로 2019~2024년 성과는 실제보다 좋아 보일 수 있다.</li>
<li><b>실제 매매와 다르다.</b> 월말 종가에 바로 거래한다고 가정했고, 세금과 호가 차이는 따로 반영하지 않았다.</li></ul>

<h2>8. 작업 방식과 출처</h2>
<p>ETF 후보, 비교 기준, 합격 기준은 AI 도구(Claude Code)가 제안한 안을 검토한 뒤 근거가 타당하다고 판단해 확정했다. 코드 작성과 계산에도 같은 도구를 활용했다.</p>
<table class="t"><thead><tr><th>결정</th><th>근거</th></tr></thead><tbody>
<tr><td style="white-space:nowrap">ETF 11종</td><td>퇴직연금에서 담을 수 있는 상품 안에서 국내외 주식, 채권, 리츠, 금으로 자산을 나눴다</td></tr>
<tr><td>비교 기준</td><td>동일비중은 예측이 필요 없는 가장 단순한 방법이고, 주식 60·채권 40은 널리 쓰이는 배분이다</td></tr>
<tr><td>합격 기준</td><td>수익률만 보면 위험을 크게 진 전략이 유리하므로 위험 대비 성과와 가장 큰 손실을 함께 봤다</td></tr></tbody></table>
<p>검증 방식은 Stefan Jansen의 <a href="https://github.com/stefan-jansen/machine-learning-for-trading">Machine Learning for Trading 3판</a> ETF 사례를 참고했다. 이 보고서는 학습용 분석이며 투자 권유가 아니다.</p>
<p class="cap">규정: <a href="https://investments.miraeasset.com/tigeretf/ko/pension/investment/list.do">TIGER ETF 연금투자 안내</a>, <a href="https://kbam.co.kr/fund/pension/guide/pension-account-investment-products-and-risk-asset-limits">KB자산운용 연금 가이드</a>, <a href="https://m.inews24.com/v/2020266">아이뉴스24(2026-10-29)</a> · 가격: 네이버 금융, 야후 파이낸스</p>
<h2>부록. 시도한 전략 전체</h2>
<p>좋은 결과만 고르지 않았음을 보이기 위해 돌려 본 설정을 모두 적는다. 민감도 확인용 결과는 전략을 고르는 데 쓰지 않았다.</p>
<table class="t"><thead><tr><th>번호</th><th>전략과 설정</th><th>샤프비율 (2019~2024년)</th><th>용도와 판단</th></tr></thead><tbody>{trials}</tbody></table>
</html>"""

page = HERE / "보고서.html"
page.write_text(html, encoding="utf-8")
pdf = HERE / "연금ETF_자산배분_보고서.pdf"
subprocess.run([EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", page.as_uri()],
               check=True, timeout=60, capture_output=True)
print(pdf, pdf.stat().st_size)
