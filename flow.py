"""세력찾기: 거래량과 거래대금이 며칠째 느는데 주가는 아직 급등하지 않은 종목을 찾아, 급등할 가능성이 높은 순서로 날마다 적는다

- 매집 신호: 시가총액 500억 원, 20일 평균 거래대금 5억 원이 넘는 종목 가운데 거래가 며칠째 늘었고(rising) 주가는 아직 급등하지 않은 것(quiet)
- 급등: 목록에 오른 다음 거래일 시가에서 20거래일 안에 한 번이라도 30% 넘게 오른 것
- 가능성: 종목마다 161가지(거래량과 거래대금이 는 모양, OBV, CLV, VWAP·AVWAP, 횡보 폭, 지난 급등, 함께 움직이는 종목 등)를 재서 그날 살핀 종목 안의
  순위(0~250)로 바꾸고, 과거에서 배운 결정 나무로 점수를 매긴다. 거기에 시장이 요즘 얼마나 들썩이는지를 더해, 과거에 그런 종목이 급등한 비율로 바꾼다
- 가능성이 기준선(15%, 시장이 들썩여 아무 종목의 가능성도 높은 때에는 그 1.2배)을 넘는 종목은 모두 적는다. 열 종목이 안 되면 그다음으로 높은 종목으로 열까지 채운다
- record/flow.json: 날마다의 목록과, 목록에 오른 종목이 그 뒤 급등했는지 (records 브랜치). 한 번 남긴 목록은 고치지 않는다
- site/flow.json: 화면과 텔레그램에 쓸 내용
점수의 숫자는 research/flow_model.json, 과거 결과는 research/flow.json 에 있다. 만들고 검증한 과정은 research/flow_study.py
"""
import bisect
import heapq
import math
import os
import statistics as st
import sys
from array import array
from itertools import accumulate

from picks import RESEARCH, HERE, caution, dot, num, read, write

RECORD = os.path.join(HERE, "record", "flow.json")
OUT = os.path.join(HERE, "site", "flow.json")
VER = 2  # 기록의 방식 번호
START = "2026-12-30"  # 이날 종가로 처음 목록을 만들었다
WINDOW = 271  # 신호를 재는 데 필요한 거래일 수


class Tape:
    """전 종목의 하루 시세. 사이트가 시세를 받기 전의 날과 온전히 받지 못한 날은 연구 자료(seed)로 채운다"""

    def __init__(self, data, daily, seed):
        site = data["dates"]
        early = site[0] <= seed["next"]  # 사이트 시세와 빈틈없이 이어질 때만 그 앞의 날을 쓴다
        self.days = sorted({*site, *(d for d in seed["days"] if early or d >= site[0])})
        self.at = {d: t for t, d in enumerate(self.days)}
        self.site = {self.at[d]: i for i, d in enumerate(site)}
        self.old = [(k, self.at[d]) for k, d in enumerate(seed["days"]) if d in self.at]
        odd, filled = {*data["partial"], *data["restored"]}, {t for _, t in self.old}
        self.new = [(t, i) for t, i in sorted(self.site.items()) if t not in filled]
        # 시세가 온전한 날인지. 온전하지 않은 날에는 목록을 만들지 않는다
        self.whole = [t not in self.site or bool(daily[self.site[t]]) and (t in filled or d not in odd) for t, d in enumerate(self.days)]
        # 거래량까지 아는 날의 수. 장중에 받은 날은 종목의 잘못이 아니므로 기간을 셀 때 빼놓는다
        self.tick = list(accumulate(int(w or t in filled) for t, w in enumerate(self.whole)))
        self.daily, self.seed, self.unit, self.memo = daily, seed["rows"], seed["unit"], {}

    def rows(self, c):
        """[(날, 시가, 고가, 저가, 종가, 기준가, 거래량, 거래대금, 시가총액)]. 모르는 값은 None"""
        old = self.seed.get(c)
        out = [(t, x[3] + x[0], x[3] + x[1], x[3] - x[2], x[3], x[3] - x[4], x[5], x[6] * self.unit, x[3] * x[7]) for k, t in self.old if old and (x := old[k])]
        for t, i in self.new:
            x = self.daily[i] and self.daily[i].get(c)
            close, *v = (num(x[k]) for k in ("Close", "Changes", "Open", "High", "Low", "Volume", "Amount", "Marcap")) if x else (0,)
            if self.whole[t]:
                if close > 0:
                    out.append((t, v[1], v[2], v[3], close, close - v[0], *v[4:]))
                continue
            # 장중에 받은 날과 빠진 날: 종가는 다음 거래일의 기준가로 채우고 거래량은 비워 둔다
            q = i + 1 < len(self.daily) and self.daily[i + 1] and self.daily[i + 1].get(c)
            real = num(q["Close"]) - num(q["Changes"]) if q else 0
            if real <= 0 or close and abs(real / close - 1) > .35:  # 다음 날 액면분할 등으로 기준가가 바뀐 종목
                real = close
            if real > 0:
                out.append((t, 0, 0, 0, real, close - v[0] if close else None, None, None, None))
        return sorted(out, key=lambda x: x[0])

    def stock(self, c):
        """거래가 있었던 날의 {D 날, K 그날까지의 날수, O H L C 기준가로 이어 붙인 가격, V A M}과
        모든 날의 {날: (종가/기준가, 거래량)}"""
        if c in self.memo:
            return self.memo[c]
        s, path, adj, last = {k: [] for k in "DKOHLCVAM"}, {}, None, None
        for t, o, h, l, close, base, v, a, m in self.rows(c):
            if base is None:  # 시세가 통째로 빠진 날: 전날 종가가 기준가다
                base = last if last and abs(close / last - 1) <= .35 else close
            g = close / base if base > 0 else 1
            g = g if .05 < g < 20 else 1
            adj, last = adj * g if adj else close, close
            o = o if o > 0 else close
            h, l = max(h if h > 0 else close, o, close), min(l if l > 0 else close, o, close)
            path[t] = g, v or 0
            if v and a:
                k = adj / close
                for key, x in zip("DKOHLCVAM", (t, self.tick[t], o * k, h * k, l * k, adj, v / k, a, m)):
                    s[key].append(x)
        self.memo[c] = s, path
        return self.memo[c]


def measure(s, n):
    """앞에서부터 n개의 거래일로 잰 신호 150가지. 연구에 쓴 계산과 같다"""
    K, O, H, L, C, V, A, M = (s[k][max(0, n - WINDOW):n] for k in "KOHLCVAM")
    n = len(C)
    i, c, w0 = n - 1, C[-1], min(250, n)
    P = [C[0], *C[:-1]]
    r = [a / b - 1 for a, b in zip(C, P)]
    w = [a - b for a, b in zip(H, L)]
    sign = [1 if a > b * (1 + 1e-6) else -1 if a < b * (1 - 1e-6) else 0 for a, b in zip(C, P)]
    clv = [((a - l) - (h - a)) / q if q > 0 else 0. for a, h, l, q in zip(C, H, L, w)]
    low = [(min(o, a) - l) / q if q > 0 else 0. for o, a, l, q in zip(O, C, L, w)]
    top = [(h - max(o, a)) / q if q > 0 else 0. for o, a, h, q in zip(O, C, H, w)]
    sv, cv_ = [a * b for a, b in zip(sign, V)], [a * b for a, b in zip(clv, V)]
    sv_ = [0, *accumulate(V)]
    total = lambda a, k: sum(a[-k:])
    mean = lambda a, k: sum(a[-k:]) / k
    vol = lambda a, b=0: (sv_[n - b] - sv_[n - a - b]) / a  # b일 전까지 a일 평균 거래량
    hi, lo = lambda a, k: max(a[-k:]), lambda a, k: min(a[-k:])
    log = math.log
    f = {"r1": r[i]} | {f"r{k}": c / C[i - k] - 1 for k in (3, 5, 10, 20, 40, 60, 120)}
    f["r250"] = c / C[i - 250] - 1 if i >= 250 and K[i] - K[i - 250] < 275 else None
    for k in (10, 20, 40, 60):
        f[f"box{k}"] = hi(H, k) / lo(L, k) - 1
    cx, cn = {k: hi(C, k) for k in (20, 60, 120)}, {k: lo(C, k) for k in (20, 60, 120)}
    f["cbox20"], f["cbox60"] = cx[20] / cn[20] - 1, cx[60] / cn[60] - 1
    for k in (20, 60, 250):
        h, l = hi(H, min(k, n)), lo(L, min(k, n))
        f[f"pos{k}"] = (c - l) / (h - l) if h > l else .5
    f["hi60"], f["hi250"], f["lo250"] = c / cx[60] - 1, c / hi(C, w0) - 1, c / lo(C, w0) - 1

    def sd(k):
        m = total(r, k) / k
        return math.sqrt(max(0., sum(q * q for q in r[-k:]) / k - m * m))
    f["vol20"], f["vol60"], f["vol120"] = sd(20), sd(60), sd(120)
    f["volc"] = f["vol20"] / f["vol120"] if f["vol120"] > 0 else None
    tr = [(max(h, p) - min(l, p)) / p for h, l, p in zip(H, L, P)]
    a60 = mean(tr, 60)
    f["atrc"] = mean(tr, 5) / a60 if a60 > 0 else None
    ma = [mean(C, k) for k in (5, 20, 60, 120)]
    f["ma20"], f["ma60"], f["ma120"] = (c / q - 1 for q in ma[1:])
    mid = sum(ma) / 4
    f["magap"] = math.sqrt(sum((q - mid) ** 2 for q in ma) / 4) / c
    f["max20"], f["max60"] = hi(r, 20), hi(r, 60)
    f["nlim250"], f["nbig250"] = sum(q >= .29 for q in r[-w0:]), sum(q >= .10 for q in r[-w0:])
    f["v1_20"] = log(V[i] / vol(20, 1))
    for a, b in ((3, 20), (5, 20), (5, 60), (10, 60), (20, 60), (20, 120)):
        f[f"v{a}_{b}"] = log(vol(a) / vol(100 if b == 120 else b, a))
    f["v60_250"] = log(vol(60) / vol(190, 60)) if i >= 249 else None
    med = lambda a, b: max(st.median(V[a:b]), 1.)
    f["vm5_60"] = log(med(i - 4, n) / med(i - 64, i - 4))
    f["vm10_60"] = log(med(i - 9, n) / med(i - 69, i - 9))
    f["vm20_120"] = log(med(i - 19, n) / med(i - 119, i - 19))
    many = 1.5 * vol(60, 20)
    for k in (5, 10, 20):
        f[f"nv{k}"] = sum(q > many for q in V[-k:])
    lv = [log(max(q, 1.)) for q in V[-20:]]
    for k in (10, 20):
        v, x = lv[-k:], (k - 1) / 2
        m = sum(v) / k
        f[f"vsl{k}"] = sum((j - x) * (q - m) for j, q in enumerate(v)) / sum((j - x) ** 2 for j in range(k))
    f["dry3"] = vol(3) / hi(V, 20)
    m20, m60 = vol(20), vol(60)
    f["vcv20"] = math.sqrt(max(0., sum(q * q for q in V[-20:]) / 20 - m20 * m20)) / m20
    turn = [a / m if m > 0 else 0. for a, m in zip(A, M)]
    f["lamt20"] = log(mean(A, 20))
    f["turn20"], f["turn250"] = log(max(mean(turn, 20), 1e-7)), log(max(mean(turn, w0), 1e-7))
    for k in (1, 5, 10, 20):
        f[f"clv{k}"] = mean(clv, k)
    flow = lambda a, k: total(a, k) / total(V, k)
    for k in (5, 10, 20, 60):
        f[f"cmf{k}"], f[f"obv{k}"] = flow(cv_, k), flow(sv, k)
    f["obv120"] = flow(sv, 120)
    spot = lambda q, a, b: (q - a) / (b - a) if b > a else .5
    obv, ad = list(accumulate(sv)), list(accumulate(cv_))
    p60, p120 = spot(c, cn[60], cx[60]), spot(c, cn[120], cx[120])
    for key, a, k, p in (("obvp60", obv, 60, p60), ("obvp120", obv, 120, p120), ("adp60", ad, 60, p60)):
        f[key] = spot(a[i], lo(a, k), hi(a, k))
        f[key.replace("p", "d", 1) if key != "adp60" else "add60"] = f[key] - p
    for k, m in ((20, m20), (60, m60)):
        up = sum(v for v, q in zip(V[-k:], sign[-k:]) if q > 0)
        dn = sum(v for v, q in zip(V[-k:], sign[-k:]) if q < 0)
        f[f"ud{k}"] = log((up + m) / (dn + m))
    sa_ = [0, *accumulate(A)]
    above = lambda j: c * (sv_[n] - sv_[j]) / (sa_[n] - sa_[j]) - 1  # j번째 날부터 지금까지 거래된 평균 가격보다 얼마나 위인지
    one = [a * v / q - 1 for a, v, q in zip(C[-5:], V[-5:], A[-5:])]
    f["vw1"], f["vw5"] = one[-1], sum(one) / 5
    f["vw20"], f["vw60"], f["vw120"] = above(i - 19), above(i - 59), above(i - 119)
    last = lambda a, k, best: max(j for j in range(n - k, n) if a[j] == best(a[-k:]))
    jv = last(V, 60, max)
    f["avl60"], f["avl120"] = above(last(L, 60, min)), above(last(L, 120, min))
    f["avv60"], f["avv120"], f["dsv60"] = above(jv), above(last(V, 120, max)), i - jv
    f["avh120"], f["avh250"] = above(last(H, 120, max)), above(last(H, w0, max))
    soak, spike, surge = [], [], 0
    for j in range(i - 59, n):
        base = (sv_[j] - sv_[j - 20]) / 20 if j >= 20 else 1e30
        soak.append(V[j] >= 2 * base and abs(r[j]) < .03)  # 거래량은 두 배인데 주가는 거의 그대로인 날
        spike.append(V[j] >= 3 * base and H[j] / P[j] - 1 >= .08 and w[j] > 0 and top[j] >= .5 and r[j] < .10)  # 크게 올랐다가 긴 윗꼬리를 남긴 날
        if i - 20 <= j < i and V[j] >= 4 * base and r[j] >= .10 and C[j] > O[j]:
            surge = r[j]
    f["abs20"], f["abs60"], f["mjb20"], f["mjb60"], f["gjb20"] = sum(soak[-20:]), sum(soak), sum(spike[-20:]), sum(spike), surge
    f["eff20"] = log(max(f["box20"], .01)) - f["v20_60"]
    ill = [abs(q) / max(a, 1e5) * 1e9 for q, a in zip(r[-60:], A[-60:])]
    f["illc"] = log(max(mean(ill, 5), 1e-6) / max(mean(ill, 60), 1e-6))
    for k in (5, 20):
        f[f"lt{k}"], f[f"ut{k}"] = mean(low, k), mean(top, k)
    f["up10"], f["up20"] = (sum(q > 0 for q in sign[-k:]) for k in (10, 20))
    f["on20"] = sum(o / p - 1 for o, p in zip(O[-20:], P[-20:]))
    f["in20"] = sum(a / o - 1 for o, a in zip(O[-20:], C[-20:]))
    f["lcap"] = log(M[i])

    # 여기부터는 며칠짜리 매집과 지난 급등을 더 자세히 재는 신호
    amt = lambda a, b=0: (sa_[n - b] - sa_[n - a - b]) / a  # b일 전까지 a일 평균 거래대금
    f["a1_20"], f["v1_5"] = log(A[i] / amt(20, 1)), log(V[i] / vol(5, 1))
    for a, b in ((3, 20), (5, 20), (5, 60), (10, 60), (5, 5)):
        f[f"a{a}_{b}"] = log(amt(a) / amt(b, a))
    f["v5_5"] = log(vol(5) / vol(5, 5))
    for key, a in (("vsl5", V), ("asl5", A)):
        v = [log(max(q, 1.)) for q in a[-5:]]
        f[key] = sum((j - 2) * q for j, q in enumerate(v)) / 10
    f["inc5"] = sum(a > b for a, b in zip(V[-5:], V[-6:-1]))
    f["min3_20"], f["min5_20"] = (log(max(lo(V, k), 1.) / vol(20, k)) for k in (3, 5))

    def days(level):
        """거래량이 level을 넘은 날이 오늘까지 며칠째인지. 하루쯤 쉰 것은 봐준다"""
        k = miss = 0
        for q in reversed(V[-60:]):
            k, miss = (k + 1, 0) if q > level else (k, miss + 1)
            if miss > 1:
                break
        return k
    usual = vol(60, 20)
    f["run13"], f["run20"] = days(1.3 * usual), days(2 * usual)
    f["box5"], f["max5"], f["max10"] = hi(H, 5) / lo(L, 5) - 1, hi(r, 5), hi(r, 10)
    f["hi20"], f["hi120"] = (c / max(C[max(i - k, 0):i]) - 1 for k in (20, 120))
    for k in (5, 10):
        up, dn = (sum(v for v, q in zip(V[-k:], sign[-k:]) if q == x) for x in (1, -1))
        f[f"ud{k}"] = log((up + m20) / (dn + m20))
    jv = last(V, 20, max)
    f["vw10"], f["avv20"], f["dsv20"] = above(i - 9), above(jv), i - jv
    f["turn5"], f["turn1"] = log(max(mean(turn, 5), 1e-7)), log(max(turn[i], 1e-7))
    first = lambda a, k=250: next((j for j, q in enumerate(reversed(a[-k:])) if q), None)  # 뒤에서부터 처음 참인 것이 며칠 전인지
    run = first([q != sign[i] for q in sign])
    f["upd"] = sign[i] * (n if run is None else run)
    far = first([abs(q / c - 1) > .15 for q in C[max(i - 249, 0):i]])
    f["base15"] = min(i, 249) if far is None else far  # 지금 값의 위아래 15% 안에 며칠째 머무는지
    leap = [C[j] / C[j - 20] - 1 >= .30 for j in range(max(20, i - 249), n)]  # 한 달 사이 30% 넘게 오른 날
    for key, a in (("dsbig", [q >= .10 for q in r[-w0:]]), ("dssur", leap)):
        k = first(a)
        f[key] = 250 if k is None else k
    f["nsur"] = sum(leap)
    f["tr1"], f["trx"] = tr[i], log(max(tr[i], 1e-4) / max(sum(tr[-21:-1]) / 20, 1e-4))
    f["gap1"], f["body1"], f["atr20"] = O[i] / C[i - 1] - 1, c / O[i] - 1, mean(tr, 20)
    sc, sq = [0, *accumulate(C)], [0, *accumulate(q * q for q in C)]

    def band(j):
        """볼린저 밴드의 폭"""
        m = (sc[j + 1] - sc[j - 19]) / 20
        return 4 * math.sqrt(max(0., (sq[j + 1] - sq[j - 19]) / 20 - m * m)) / m
    bw = [band(j) for j in range(max(i - 119, 19), n)]
    f["bbw"], f["bbr"] = bw[-1], log(max(bw[-1], 1e-4) / max(min(bw), 1e-4))
    f["soak10"] = sum(V[j] >= 1.5 * (sv_[j] - sv_[j - 20]) / 20 and abs(r[j]) < .03 for j in range(i - 9, n))
    f["stair"] = sum(amt(5, k) > amt(5, k + 5) for k in (0, 5, 10))  # 5일마다 평균 거래대금이 늘어 온 횟수
    f["clv3"], f["cmf3"], f["obv3"] = mean(clv, 3), flow(cv_, 3), flow(sv, 3)
    f["newv60"] = log(max(hi(V, 5), 1.) / max(max(V[i - 60:i - 4]), 1.))
    f["pv10"] = f["v10_60"] - log(max(f["box10"], .01))
    return f


def scan(tape, t):
    """t일에 살펴볼 종목 {종목: 신호}. 관리·환기종목과 스팩, 시가총액 300억 원이나 20일 평균 거래대금 3억 원 아래, 상장한 지 얼마 안 됐거나 오래 멈췄던 종목은 뺀다"""
    out, day = {}, tape.daily[tape.site[t]]
    for c in sorted(day):
        r = day[c]
        if c[-1] != "0" or r["MarketId"] not in ("STK", "KSQ") or caution(r) or num(r["Marcap"]) < 3e10 or num(r["Amount"]) < 5e7:
            continue
        s, _ = tape.stock(c)
        n = bisect.bisect_right(s["D"], t)
        if n < 126 or s["D"][n - 1] != t or tape.tick[t] - s["K"][n - 121] > 132 or sum(s["A"][n - 20:n]) / 20 < 3e8:
            continue
        out[c] = measure(s, n) | {"lpx": math.log(num(r["Close"])), "kq": int(r["MarketId"] == "KSQ")}
    return out


def pack(tape, t, codes):
    """함께 움직이는 종목. 지난 120거래일의 하루하루 등락(시장 평균을 뺀 것)이 가장 비슷한 열 종목이 요즘 얼마나 올랐는지.
    {종목: (신호 9가지, [(닮은 정도, 종목)])}"""
    move, vol = {}, {}
    for c, r in tape.daily[tape.site[t]].items():
        if c[-1] != "0" or r["MarketId"] not in ("STK", "KSQ") or caution(r):
            continue
        path = tape.stock(c)[1]
        g = [path.get(k, (None, 0)) for k in range(t - 119, t + 1)]
        v = [None if a is None or abs(a - 1) > .31 else a - 1 for a, _ in g]
        if sum(x is not None for x in v) >= 100 and sum(b > 0 for _, b in g) >= 100:
            move[c] = [x or 0. for x in v]
            vol[c] = math.log((sum(b for _, b in g[-5:]) / 5 + 1) / (sum(b for _, b in g[-65:-5]) / 60 + 1))
    mid = [sum(day) / len(move) for day in zip(*move.values())]
    lead, shape = {}, {}
    for c, v in move.items():
        gap = [x - m for x, m in zip(v, mid)]
        lead[c] = gap[-1], sum(gap[-5:]), sum(gap[-20:]), sum(x >= .10 for x in v[-5:]), vol[c], max(v[-5:])
        gap = [min(max(x, -.15), .15) for x in gap]
        m = sum(gap) / 120
        size = math.sqrt(sum((x - m) ** 2 for x in gap)) + 1e-9
        shape[c] = [(x - m) / size for x in gap]
    out = {}
    for c in codes:
        if c not in shape:
            continue
        own, best = shape[c], []
        for o, other in shape.items():
            q = dot(own, other)
            if len(best) < 11:
                heapq.heappush(best, (q, o))
            elif q > best[0][0]:
                heapq.heapreplace(best, (q, o))
        best = [x for x in sorted(best, reverse=True) if x[1] != c][:10]
        r1, r5, r20, big, v5, mx = zip(*(lead[o] for _, o in best))
        out[c] = {"pr1": sum(r1) / 10, "pr5": sum(r5) / 10, "pr20": sum(r20) / 10, "pbig5": sum(big) / 10, "pcor": sum(q for q, _ in best) / 10,
                  "ppair": best[0][0], "pv5": sum(v5) / 10, "pmx5": max(mx), "pown5": sum(r5) / 10 - lead[c][1]}, best
    return out


def place(vals):
    """순위 0~250. 같은 값은 평균 순위, 값이 없으면 한가운데. 연구 자료와 같은 정밀도(32비트)로 견준다"""
    vals = [q if q is None else array("f", [q])[0] for q in vals]
    v = sorted(q for q in vals if q is not None)
    if len(v) < 30:
        return [125] * len(vals)
    return [125 if q is None else int(125 * (bisect.bisect_left(v, q) + bisect.bisect_right(v, q) - 1) / (len(v) - 1) + .5) for q in vals]


def score(X, model):
    """순위 표(종목 x 신호) → 점수와, 점수를 주제별로 나눈 값. 모두 그날 살핀 종목의 평균 대비, 표준편차 단위다"""
    names, n, m = model["names"], len(X), len(model["themes"])
    theme = [0] * len(names)
    for i, v in enumerate(model["themes"].values()):
        for k in v:
            theme[names.index(k)] = i
    total, part = [0.] * n, [[0.] * m for _ in X]
    for group in model["groups"].values():
        raw, own = [0.] * n, [[0.] * m for _ in X]
        for g in group:
            F, T, L, R, V, leaf = (g[k] for k in ("f", "t", "l", "r", "v", "leaf"))
            for i, x in enumerate(X):
                w = own[i]
                for q in g["root"]:
                    while q >= 0:
                        k, now = F[q], V[q]
                        q = L[q] if x[k] <= T[q] else R[q]
                        w[theme[k]] += (V[q] if q >= 0 else leaf[~q]) - now  # 갈림길마다 점수가 얼마나 달라졌는지
                    raw[i] += leaf[~q]
        mean, sd = sum(raw) / n, st.pstdev(raw)
        for i in range(n):
            total[i] += (raw[i] - mean) / sd
            for j in range(m):
                part[i][j] += own[i][j] / sd
    sd, mid = st.pstdev(total), [sum(v) / n for v in zip(*part)]
    return [q / sd for q in total], [[(q - z) / sd for q, z in zip(v, mid)] for v in part]


def rising(f):
    """거래가 며칠째 늘었나: 5일 평균 거래대금이 그 앞 60일 평균의 1.5배를 넘고 닷새 중 사흘 넘게 거래량이 평소의 1.5배를 넘었거나,
    20일 평균 거래량이 그 앞 100일 평균의 1.5배를 넘은 채 아직 식지 않은 것"""
    return f["a5_60"] > math.log(1.5) and f["nv5"] >= 3 or f["v20_120"] > math.log(1.5) and f["a5_60"] > math.log(1.2)


def quiet(f):
    """주가는 아직 급등하지 않았나: 5거래일 동안 -5~+10%, 그 사이 하루에 12% 넘게 오른 날이 없고, 20거래일 동안 -15~+20%"""
    return -.05 < f["r5"] < .10 and f["max5"] < .12 and -.15 < f["r20"] < .20


def trace(f):
    """화면에 보여줄 흔적. 이름은 TRACE"""
    p = lambda k: round(100 * f[k], 1)
    x = lambda k: round(math.exp(f[k]), 2)
    return [x("a5_60"), x("v20_120"), f["run13"], p("r5"), p("r20"), p("box20"), p("obv20"), p("clv20"), p("avv60"), p("hi250"), p("lo250"), f["nbig250"], round(x("lamt20") / 1e8, 1)]


# 5일 거래대금 배수, 20일 거래량 배수, 거래량이 평소의 1.3배를 넘은 지 며칠째, 5일 등락, 20일 등락, 20일 폭, 20일 OBV(거래량 대비 %), 20일 CLV 평균(%),
# 두 달 사이 거래량이 가장 많던 날부터의 평균 단가 대비, 1년 최고 종가 대비, 1년 최저 종가 대비, 1년 동안 10% 넘게 오른 날, 20일 평균 거래대금(억 원)
TRACE = "money volume days r5 r20 box obv clv avwap high low big amount".split()


def bars(s, t):
    """화면에 그릴 하루 거래대금(억 원): [평소(20거래일 전까지 60거래일 평균), 최근 60거래일의 하루하루]. 거래가 없었거나 모르는 날은 None"""
    n, unit = bisect.bisect_right(s["D"], t), lambda x: x and round(x / 1e8, None if x > 1e9 else 1)
    day = dict(zip(s["D"][:n], s["A"]))
    return [unit(sum(s["A"][n - 80:n - 20]) / 60), [unit(day.get(k)) for k in range(t - 59, t + 1)]]


def why(f, tape, c, t):
    """어제 목록에 있던 종목이 빠진 까닭"""
    if c not in f:
        s = tape.stock(c)[0]["D"]
        return "stop" if not s or s[bisect.bisect_right(s, t) - 1] != t else "small"  # 거래가 없었거나, 회사 크기나 거래대금이 기준 아래로 줄었다
    f = f[c]
    return "up" if f["r5"] >= .10 or f["max5"] >= .12 or f["r20"] >= .20 else "down" if f["r5"] <= -.05 or f["r20"] <= -.15 else "calm" if not rising(f) else "low"


def look(tape, t, model, was=()):
    """t일 종가로 만든 목록. was: 하루 전 목록의 종목"""
    f, rule = scan(tape, t), model["rule"]
    if len(f) < 300:
        raise RuntimeError(f"살펴본 종목이 너무 적습니다: {len(f)}")
    codes, kin = list(f), pack(tape, t, f)
    for c in codes:
        f[c] |= kin[c][0] if c in kin else dict.fromkeys(("pr1", "pr5", "pr20", "pbig5", "pcor", "ppair", "pv5", "pmx5", "pown5"))
    X = list(zip(*(place([f[c][k] for c in codes]) for k in model["names"])))
    total, part = score(X, model)
    main = [i for i, c in enumerate(codes) if f[c]["lcap"] > math.log(rule["cap"]) and f[c]["lamt20"] > math.log(rule["amount"])]
    # 시장이 요즘 얼마나 들썩이는지: 하루에 움직이는 폭의 평균과, 한 달 사이 30% 넘게 오른 종목의 비율
    swing, hot = sum(f[codes[i]]["atr20"] for i in main) / len(main), sum(f[codes[i]]["r20"] >= .30 for i in main) / len(main)
    mood = math.log(max(swing, 1e-4)), math.log(hot + .01)
    odds = lambda w, *x: 100 / (1 + math.exp(-sum(a * b for a, b in zip(w, (1, *x)))))
    usual, whole = odds(model["usual"], *mood), lambda x: math.floor(x + .5)
    line = max(rule["line"], whole(rule["edge"] * usual))
    found = sorted((i for i in main if rising(f[codes[i]]) and quiet(f[codes[i]])), key=lambda i: (-total[i], codes[i]))
    chance = [odds(model["chance"], total[i], *mood) for i in found]
    cut = sum(p >= line for p in chance)
    # [종목, 가능성(%), 점수(그날 살핀 종목의 평균이 50점, 표준편차가 10점), 흔적, 주제별 점수, 함께 움직이는 종목 가운데 닷새 안에 하루 10% 넘게 오른 것, 거래대금]
    show = [[c, math.floor(10 * p) / 10, 50 + whole(10 * total[i]), trace(f[c]), [round(q, 2) for q in part[i]],
             [[o, round(100 * f[o]["r5"], 1)] for _, o in kin.get(c, (0, ()))[1] if o in f and f[o]["max5"] >= .10][:3], bars(tape.stock(c)[0], t)]
            for i, p in list(zip(found, chance))[:max(cut, rule["least"])] for c in [codes[i]]]
    on = {x[0] for x in show}
    return {"seen": len(codes), "main": len(main), "n": len(found), "cut": cut, "line": line, "usual": round(usual, 1), "list": show,
            "out": {c: why(f, tape, c, t) for c in was if c not in on}}


def follow(run, tape, t, rule):
    """목록에 오른 다음 거래일 시가에서 그 뒤 얼마나 올랐는지 적는다. 20거래일이 지나면 더 고치지 않는다
    n 지난 거래일 수, hi 가장 높이 오른 폭, now 마지막 종가, hit 30%를 처음 넘은 것이 며칠째인지"""
    s, begin = tape.stock(run["c"])[0], tape.at[run["d"]]
    a, b = bisect.bisect_right(s["D"], begin), bisect.bisect_right(s["D"], min(t, begin + rule["span"]))
    run["n"] = min(t - begin, rule["span"])
    if a < b:  # 아직 다음 거래일이 오지 않았거나 거래가 멈춰 있으면 비워 둔다
        buy, high = s["O"][a], [h / s["O"][a] - 1 for h in s["H"][a:b]]
        run |= {"hi": round(100 * max(high), 1), "now": round(100 * (s["C"][b - 1] / buy - 1), 1),
                "hit": next((s["D"][a + k] - begin for k, h in enumerate(high) if h >= rule["goal"]), None)}


def advance(rec, data, daily, model, study):
    """아직 반영하지 않은 거래일을 차례로 계산한 기록을 돌려준다. 갱신을 거른 날이 있으면 빠진 날부터 계산한다
    runs: 가능성이 기준을 넘어 목록에 처음 오른 날과 그 뒤. 한 종목은 20거래일 동안 한 번만 적는다. 첫날에는 연구에서 지켜보던 것(open)을 이어받는다"""
    if rec.get("v") != VER:
        rec = {"v": VER, "last": None, "now": {}, "days": [], "runs": study["open"]}
    todo = [d for d in data["dates"] if d > (rec["last"] or "") and d >= START]
    if todo:
        tape, rule = Tape(data, daily, read(os.path.join(RESEARCH, "flow_seed.json.gz"))), model["rule"]
        if not tape.whole[tape.at[todo[-1]]]:  # 앞선 날들의 종가도 마지막 날의 기준가로 확인하므로 함께 미룬다
            raise RuntimeError(f"{todo[-1]} 시세가 덜 들어왔습니다")
        for d in todo:
            t = tape.at[d]
            if tape.whole[t]:
                now = look(tape, t, model, [x[0] for x in rec["now"].get("list", ())])
                rec["now"] = {"d": d, **now}
                rec["days"].append([d, now["cut"], [x[:2] for x in now["list"]]])
                busy = {r["c"] for r in rec["runs"] if t - tape.at.get(r["d"], -99) < rule["span"]}
                rec["runs"] += [{"c": c, "name": daily[tape.site[t]][c]["Name"], "d": d, "p": p} for c, p, *_ in now["list"][:now["cut"]] if c not in busy]
            rec["last"] = d
        for run in rec["runs"]:
            if run.get("n", 0) < rule["span"] and run["d"] in tape.at:
                follow(run, tape, tape.at[todo[-1]], rule)
    return rec


def update(data, daily):
    """오늘의 목록을 만들고 기록한다. 어느 날 종가로 계산됐는지 돌려준다"""
    load = lambda: read(RECORD) if os.path.exists(RECORD) else {}
    rec, model, study = load(), *(read(os.path.join(RESEARCH, name)) for name in ("flow_model.json", "flow.json"))
    if not data["provisional"]:  # 장중 잠정치로는 계산하지 않는다
        try:
            rec = advance(rec, data, daily, model, study)
        except Exception as e:  # 하루치를 못 해도 앞서 계산한 내용은 계속 보여주고, 다음 갱신 때 다시 한다
            print(f"::warning::세력찾기 계산을 다음 갱신으로 미룹니다: {type(e).__name__} {e}", file=sys.stderr)
            rec = load()
    if rec.get("v") != VER or not rec["now"]:
        return None
    if rec != load():
        write(RECORD, rec, separators=(",", ":"))
    write(OUT, {"v": VER, "live": START, "now": rec["now"], "days": rec["days"][-30:], "runs": rec["runs"][-900:], "trace": TRACE, "themes": list(model["themes"]),
                "rule": model["rule"], "study": {k: v for k, v in study.items() if k != "open"}}, separators=(",", ":"))
    return rec["now"]["d"]
