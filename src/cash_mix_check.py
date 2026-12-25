"""절대 모멘텀과 변동성이 같아지도록 동일비중에 단기채권을 섞은 결과(평가 구간)."""
import backtest as bt
from baselines import WALK
from momentum import absolute_momentum

px = bt.load_prices()
cash = px[bt.CASH].pct_change()
ew = bt.equal_weight(px)
goal = bt.metrics(bt.run(px, absolute_momentum(px), .001, *WALK), cash)["연변동성"]


def mix(share):
    w = ew * share
    w[bt.CASH] += (1 - share) * ew.sum(axis=1)
    return bt.metrics(bt.run(px, w, .001, *WALK), cash)


lo, hi = 0.0, 1.0
for _ in range(30):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if mix(mid)["연변동성"] < goal else (lo, mid)
print(f"동일비중 {lo:.1%} + 단기채권 {1 - lo:.1%}", {k: round(float(v), 4) for k, v in mix(lo).items()})
