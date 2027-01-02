"""세력찾기: 코스피·코스닥 모든 보통주의 거래량, 거래대금, 하루의 시가·고가·저가·종가만으로 날마다 다섯 종목을 고른다

- 종목마다 104가지를 잰다(거래량이 늘고 준 정도, OBV, CLV와 자금 흐름, 평균 매수 단가 VWAP·AVWAP, 횡보 폭, 1년 위치 등). 그날 살핀 종목 안의
  순위(0~250)로 바꾸고, 과거에서 배운 결정 나무 네 묶음으로 점수를 매긴다
- 시가총액 1,000억 원, 20일 평균 거래대금 10억 원 이상인 종목의 점수 순위가 1~5위면 다음 거래일 시가에 사고, 100위 밖으로 밀리면 다음 거래일 시가에 판다
- 주가는 횡보하는데 거래량이 느는 종목도 따로 찾아 점수 순으로 보여준다
- record/flow.json: 날마다 사고판 종목과 성적 (records 브랜치). 한 번 남긴 날은 고치지 않는다
- site/flow.json: 화면에 보여줄 요약
공식의 숫자는 research/flow_model.json, 과거 성적은 research/flow.json 에 있다. 만들고 검증한 과정은 research/flow_study.py
"""
import bisect
import math
import os
import statistics as st
import sys
from array import array
from itertools import accumulate

from picks import RESEARCH, HERE, caution, num, read, write

RECORD = os.path.join(HERE, "record", "flow.json")
OUT = os.path.join(HERE, "site", "flow.json")
VER = 1  # 기록의 방식 번호
START = "2026-12-30"  # 이날 종가로 처음 순위를 매기고 다음 거래일부터 사고판다
WINDOW = 251  # 신호를 재는 데 필요한 거래일 수


class Tape:
    """전 종목의 하루 시세. 사이트가 시세를 받기 전의 날과 온전히 받지 못한 날은 연구 자료(seed)로 채운다"""

    def __init__(self, data, daily, seed, index):
        site = data["dates"]
        early = site[0] <= seed["next"]  # 사이트 시세와 빈틈없이 이어질 때만 그 앞의 날을 쓴다
        self.days = sorted({*site, *(d for d in seed["days"] if early or d >= site[0])})
        self.at = {d: t for t, d in enumerate(self.days)}
        self.site = {self.at[d]: i for i, d in enumerate(site)}
        self.old = [(k, self.at[d]) for k, d in enumerate(seed["days"]) if d in self.at]
        odd, filled = {*data["partial"], *data["restored"]}, {t for _, t in self.old}
        self.new = [(t, i) for t, i in sorted(self.site.items()) if t not in filled]
        # 시세가 온전한 날인지. 온전하지 않은 날에는 순위를 매기지도, 사고팔지도 않는다
        self.whole = [t not in self.site or bool(daily[self.site[t]]) and (t in filled or d not in odd) for t, d in enumerate(self.days)]
        # 거래량까지 아는 날의 수. 장중에 받은 날은 종목의 잘못이 아니므로 기간을 셀 때 빼놓는다
        self.tick = list(accumulate(int(w or t in filled) for t, w in enumerate(self.whole)))
        self.daily, self.seed, self.unit, self.index, self.memo, self.marks = daily, seed["rows"], seed["unit"], index, {}, {}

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
        모든 날의 {날: (시가/기준가, 종가/기준가, 거래가 있었는지, 하루 종일 한 가격이었는지)}"""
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
            path[t] = g * o / close, g, bool(v), h <= l
            if v and a:
                k = adj / close
                for key, x in zip("DKOHLCVAM", (t, self.tick[t], o * k, h * k, l * k, adj, v / k, a, m)):
                    s[key].append(x)
        self.memo[c] = s, path
        return self.memo[c]

    def bench(self, k, t, part):
        """지수가 t일에 몇 배가 됐는지. day 전날 종가→종가, open 전날 종가→시가, rest 시가→종가"""
        x, y = (self.index[k].get(self.days[i], (0, 0)) for i in (t - 1, t))
        if not (x[1] and y[1]):
            return 1
        gap = (y[0] or x[1]) / x[1]  # 시가를 모르면 전날 종가로 본다
        return {"day": y[1] / x[1], "open": gap, "rest": y[1] / x[1] / gap}[part]


def measure(s, n):
    """앞에서부터 n개의 거래일로 잰 신호 104가지. 연구에 쓴 계산과 같다"""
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
        out[c] = measure(s, n)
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


def calm(f):
    """횡보: 20거래일 동안 가장 높은 값과 낮은 값의 차이가 20% 안이고, 20거래일 전과의 차이가 8% 안"""
    return f["box20"] <= .20 and abs(f["r20"]) <= .08


def busy(f):
    """거래량 증가: 최근 5일 평균이 그 앞 60일 평균의 1.5배를 넘음"""
    return f["v5_60"] > math.log(1.5)


def trace(f):
    """화면에 보여줄 흔적 [20일 폭, 20일 등락, 5일 거래량 배수, 1년 최고 종가 대비, 1년 최저 종가 대비, 거래량만 는 날, 10% 넘게 오른 날, 60일 OBV, 60일 자금 흐름, 1년 최고가부터의 평균 단가 대비, 20일 평균 거래대금(억)]"""
    p = lambda k: round(100 * f[k], 1)
    return [p("box20"), p("r20"), round(math.exp(f["v5_60"]), 2), p("hi250"), p("lo250"), f["abs60"], f["nbig250"], p("obv60"), p("cmf60"), p("avh250"), round(math.exp(f["lamt20"]) / 1e8, 1)]


made = []  # 마지막으로 만든 시세


def shared(data, daily, index):
    """저점돌파 찾기(low.py)와 함께 쓰는 시세. 같은 자료로 두 번 만들지 않는다"""
    if not made or made[0] is not daily:
        made[:] = [daily, Tape(data, daily, read(os.path.join(RESEARCH, "flow_seed.json.gz")), index)]
    return made[1]


def marks(tape, t, model):
    """t일에 살핀 {종목: 신호}, 신호마다의 순위, 점수, 점수를 나눈 값. 저점돌파 찾기도 같은 값을 쓰므로 계산한 것은 남겨 둔다"""
    if t not in tape.marks:
        f = scan(tape, t)
        if len(f) < 300:
            raise RuntimeError(f"살펴본 종목이 너무 적습니다: {len(f)}")
        rank = {k: place([f[c][k] for c in f]) for k in model["names"]}
        tape.marks[t] = f, rank, *score(list(zip(*rank.values())), model)
    return tape.marks[t]


def look(tape, t, model, was, held):
    """t일 종가로 매긴 순위표. was: 하루 전 순위, held: 담고 있는 종목"""
    (f, _, total, why), rule = marks(tape, t, model), model["rule"]
    codes, every = list(f), sorted(total)
    order = sorted((i for i, c in enumerate(codes) if f[c]["lamt20"] >= math.log(rule["amount"]) and f[c]["lcap"] >= math.log(rule["cap"])), key=lambda i: (-total[i], codes[i]))
    rank = {codes[i]: k + 1 for k, i in enumerate(order)}
    for i, c in enumerate(codes):  # 담은 뒤에 시가총액이나 거래대금이 기준 아래로 줄어든 종목은 점수만 견준다
        if c in held and c not in rank:
            rank[c] = .5 + sum(total[j] > total[i] for j in order)  # 3위와 4위 사이면 3.5
    above = [bisect.bisect_right(every, q) / len(every) for q in total]  # 점수가 아래에서 몇 %인지
    flat = sorted((i for i, c in enumerate(codes) if calm(f[c])), key=lambda i: -total[i])
    brief = lambda a: {codes[i]: [round(100 * above[i], 1), trace(f[codes[i]])] for i in a}
    show = sorted((i for i, c in enumerate(codes) if rank.get(c, 999) <= 30 or c in held), key=lambda i: rank[codes[i]])
    return {"seen": len(codes), "n": len(order), "rank": {c: k for c, k in rank.items() if k <= 300 or c in held},
            "top": {codes[i]: [rank[codes[i]], was.get(codes[i]), round(total[i], 2), [round(q, 2) for q in why[i]], trace(f[codes[i]])] for i in show},
            # rise: 횡보하면서 거래량이 느는 종목 모두, rest: 거래량은 늘지 않았지만 점수가 위쪽 20%인 횡보 종목
            "rise": brief(i for i in flat if busy(f[codes[i]])), "rest": brief([i for i in flat if not busy(f[codes[i]]) and above[i] >= .8 and codes[i] in rank][:10])}


def can(path, t, up):
    """시가에 사거나(up) 팔 수 있었는지. 상한가로 시작하면 못 사고, 하한가에 묶이면 못 판다"""
    o, _, traded, one = path.get(t, (1, 1, False, True))
    return traded and (o - 1 < (.145 if one else .295) if up else not (one and o - 1 < -.14))


def move(b, tape, t, rule):
    """어제 정한 대로 t일 시가에 사고팔고 종가로 평가한다. 시세가 온전하지 않은 날은 사고팔지 않고 다음 날로 미룬다"""
    half, v, at, first = rule["cost"] / 2, b["v"], b["at"], not b["v"]
    path, old = {c: tape.stock(c)[1] for c in {*v, *b["in"]}}, sum(v.values()) + b["cash"]

    def drift(part):
        for c in v:
            o, g, *_ = path[c].get(t, (1, 1))
            k = {"open": o, "day": g, "rest": g / o}[part]
            v[c] *= k
            at[c]["g"] *= k
            at[c]["h"] *= tape.bench(at[c]["m"], t, part)
    if tape.whole[t]:
        drift("open")
        for c in b["out"]:
            if can(path[c], t, False) or not any(k in path[c] for k in range(t - 9, t + 1)):  # 열흘 동안 시세가 없으면(상장폐지·합병) 마지막 가격에 정리한다
                b["cash"] += v.pop(c) * (1 - half)
                a = at.pop(c)
                b["done"].append({"c": c, "m": a["m"], "d": a["d"], "x": tape.days[t], "r": round((a["g"] * (1 - half) ** 2 - 1) * 100, 2), "i": round((a["h"] - 1) * 100, 2)})
        for c in b["in"]:
            g = min(b["cash"], old / rule["n"])  # 전날 종가로 평가한 금액을 다섯으로 나눈 만큼 산다
            if len(v) < rule["n"] and g > 1e-6 and can(path[c], t, True):
                v[c], b["cash"] = g * (1 - half), b["cash"] - g
                at[c] = {"m": "kospi" if tape.daily[tape.site[t]][c]["MarketId"] == "STK" else "kosdaq", "d": tape.days[t], "g": 1, "h": 1}
        drift("rest")
        b["in"], b["out"] = [], []
    else:
        drift("day")
    _, nav, *ix = b["nav"][-1]
    part = "day" if not first else "rest"  # 처음 사는 날은 지수도 시가부터 센다
    b["nav"].append([tape.days[t], round(nav * (sum(v.values()) + b["cash"]) / old, 4), *(round(x * (tape.bench(k, t, part) if v or not first else 1), 4) for x, k in zip(ix, ("kospi", "kosdaq")))])


def decide(b, now, d, rule):
    """다음 거래일 시가에 사고팔 종목을 정한다. in: 살 종목 뒤에, 시가에 살 수 없을 때 대신 살 다음 순위가 이어진다"""
    rank, v, n = now["rank"], b["v"], rule["n"]
    top = sorted((c for c in rank if rank[c] in range(1, n + 1)), key=rank.get)
    b["out"] = sorted(c for c in v if rank.get(c, 9999) > rule["out"])
    room = n - len(v) + len(b["out"])
    b["in"] = [c for c in top if c not in v] if room else []
    b["log"].append({"d": d, "in": b["in"][:room], "out": b["out"], "top": top, "rise": {c: x[0] for c, x in now["rise"].items()}})
    worth = sum(v.values()) + b["cash"]
    # at: 담고 있는 종목의 산 날, 그 뒤의 등락률(종목, 지수), 지금 비중
    at = {c: [a["d"], round((a["g"] - 1) * 100, 2), round((a["h"] - 1) * 100, 2), round(100 * v[c] / worth, 1)] for c, a in b["at"].items()}
    return {"d": d, **now, "in": b["in"][:room], "spare": b["in"][room:], "out": b["out"], "at": at}


def advance(rec, data, daily, index, model):
    """아직 반영하지 않은 거래일을 차례로 계산한 기록을 돌려준다. 갱신을 거른 날이 있으면 빠진 날부터 계산한다"""
    if rec.get("v") != VER:
        rec = {"v": VER, "last": None, "now": {}, "book": {"v": {}, "cash": 100, "in": [], "out": [], "at": {}, "nav": [[START, 100, 100, 100]], "log": [], "done": []}}
    todo = [d for d in data["dates"] if d > (rec["last"] or "") and d >= START]
    if todo:
        tape, b = shared(data, daily, index), rec["book"]
        if not tape.whole[tape.at[todo[-1]]]:  # 앞선 날들의 종가도 마지막 날의 기준가로 확인하므로 함께 미룬다
            raise RuntimeError(f"{todo[-1]} 시세가 덜 들어왔습니다")
        for d in todo:
            t = tape.at[d]
            if rec["last"]:
                move(b, tape, t, model["rule"])
            if tape.whole[t]:
                rec["now"] = decide(b, look(tape, t, model, rec["now"].get("rank", {}), b["v"]), d, model["rule"])
            rec["last"] = d
    return rec


def update(data, daily, index):
    """index: {"kospi"|"kosdaq": {날짜: (시가, 종가)}}. 어느 날 종가로 계산됐는지 돌려준다"""
    load = lambda: read(RECORD) if os.path.exists(RECORD) else {}
    rec, model = load(), read(os.path.join(RESEARCH, "flow_model.json"))
    if not data["provisional"]:  # 장중 잠정치로는 계산하지 않는다
        try:
            rec = advance(rec, data, daily, index, model)
        except Exception as e:  # 하루치를 못 해도 앞서 계산한 내용은 계속 보여주고, 다음 갱신 때 다시 한다
            print(f"::warning::세력찾기 계산을 다음 갱신으로 미룹니다: {type(e).__name__} {e}", file=sys.stderr)
            rec = load()
    if rec.get("v") != VER or not rec["now"]:
        return None
    if rec != load():
        write(RECORD, rec, separators=(",", ":"))
    b, now = rec["book"], {k: v for k, v in rec["now"].items() if k != "rank"}
    write(OUT, {"v": VER, "now": now, "live": START, "nav": b["nav"], "log": [{k: x[k] for k in ("d", "in", "out", "top")} for x in b["log"][-60:]], "done": b["done"][-300:],
                "themes": list(model["themes"]), "rule": model["rule"], "study": read(os.path.join(RESEARCH, "flow.json"))}, separators=(",", ":"))
    return rec["now"]["d"]
