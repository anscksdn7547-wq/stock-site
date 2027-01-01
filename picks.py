"""추세 후보찾기: 코스피200·코스닥150에서 날마다 다섯 종목씩 고른다. 공식을 만들고 검증한 과정은 research/daily.py

- 신호 89가지를 편입 종목 안의 순위(0~250)로 바꾸고, 과거에서 배운 결정 나무 16묶음의 점수에 1년 추세 점수를 절반 비중으로 더한다
- 지수가 자기 평균보다 위에 있으면(좋은 시장) 최근 강한 종목에, 아래에 있으면(나쁜 시장) 최근 눌린 종목에 점수를 더 준다
- 이미 담고 있는 종목에는 가산점을 더해 순위를 매긴다. 1~5위에 들면 다음 거래일 시가에 사고, 6위 아래로 밀리면 다음 거래일 시가에 판다. 한 달에 50% 넘게 오른 종목은 새로 사지 않는다
- 다섯 종목을 같은 금액으로 시작하고, 판 돈으로 새 종목을 산다
- 장이 끝나고 종가가 확정될 때마다 다시 계산한다. 갱신을 거른 날이 있으면 빠진 날부터 차례로 계산한다
- record/record.json: 날마다 사고판 종목과 성적 (records 브랜치). 한 번 남긴 날은 고치지 않는다
- site/picks.json: 화면에 보여줄 요약
공식의 숫자는 research/model.json 에 있다. 여기서 계산 방법을 바꾸면 research/daily.json 의 과거 성적과 맞지 않게 된다.
"""
import bisect
import gzip
import json
import heapq
import math
import operator
import os
import statistics as st
import sys
from array import array

HERE = os.path.dirname(os.path.abspath(__file__))
RECORD = os.path.join(HERE, "record", "record.json")
RESEARCH = os.path.join(HERE, "research")
OUT = os.path.join(HERE, "site", "picks.json")
SEG = {"k200": (0, 200), "q150": (1, 150)}  # 시장, 편입 수
VER = 6  # 기록의 방식 번호. 방식이 바뀌면 예전 기록은 old에 보관하고 새로 센다
SPAN = ((1, 0), (5, 0), (20, 0), (60, 0), (120, 20))  # 비슷한 종목과 비교하는 기간
dot = getattr(math, "sumprod", None) or (lambda a, b: sum(map(operator.mul, a, b)))


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return 0.0


def read(path):
    with (gzip.open if path.endswith(".gz") else open)(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def write(path, data, **kw):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, **kw)
    os.replace(path + ".tmp", path)


def rank(vals):
    """{종목: 값} → {종목: 백분위(0~1, 같은 값은 평균 순위)}"""
    v = sorted(vals.values())
    return {c: (bisect.bisect_left(v, x) + bisect.bisect_right(v, x) + 1) / 2 / len(v) for c, x in vals.items()}


def caution(r):
    tag = (r.get("Dept") or "") + r["Name"]
    return any(w in tag for w in ("관리종목", "투자주의환기", "SPAC", "스팩"))


class Market:
    """전 종목 자료: 위험 신호와 편입 명단"""

    def __init__(self, data, daily):
        self.days, self.daily = data["dates"], daily
        self.odd = set(data["partial"]) | set(data["restored"])
        self.stock = {}
        for s in data["stocks"]:
            full, last = [], None
            for v in s[14]:
                last = v if v is not None else last
                full.append(last)
            self.stock[s[0]] = (s[14], full)

    def risk(self, t):
        """위험 신호: 시가총액 1,000억 원, 평균 거래대금 10억 원 이상인 종목 가운데 변동·거래 과열 상위 10%, 당일 15% 이상 급등"""
        whole = [i for i in range(t, -1, -1) if self.daily[i] and (i == t or self.days[i] not in self.odd)][:20]
        f = {}
        for c, r in self.daily[t].items():
            if c not in self.stock or c[-1] != "0" or caution(r) or num(r["Volume"]) <= 0 or num(r["Marcap"]) < 1e11 or num(r["Amount"]) < 5e8:
                continue
            raw, full = self.stock[c]
            amt = sum(num(self.daily[i][c]["Amount"]) for i in whole if c in self.daily[i]) / len(whole)
            day = [raw[i] / full[i - 1] - 1 for i in range(max(1, t - 59), t + 1) if raw[i] and full[i - 1]]
            if amt >= 1e9 and raw[t] and len(day) >= 48 and sum(v is not None for v in raw[:t + 1]) >= 120:
                f[c] = (st.stdev(day), amt / num(r["Marcap"]), raw[t] / full[t - 1] - 1)
        if len(f) < 100:
            raise RuntimeError(f"대상 종목이 너무 적습니다: {len(f)}")
        vol, turn = (rank({c: v[k] for c, v in f.items()}) for k in (0, 1))
        why = {c: [k for k, yes in (("vol", vol[c] >= .9), ("turn", turn[c] >= .9), ("day", f[c][2] >= .15)) if yes] for c in sorted(f)}
        return {c: w for c, w in why.items() if w}, len(f)

    def members(self, seg, t, old):
        """t일 이전 약 6개월의 평균 시가총액으로 재현한 편입 명단"""
        m, size = SEG[seg]
        cap, amt = {}, {}
        span = [i for i in range(max(0, t - 122), t + 1) if self.daily[i]]
        for i in span:
            for c, r in self.daily[i].items():
                if c[-1] == "0" and r["MarketId"] == ("KSQ" if m else "STK") and num(r["Close"]) > 0:
                    cap.setdefault(c, []).append(num(r["Marcap"]))
                    amt[c] = amt.get(c, 0) + num(r["Amount"])
        ok = [c for c in sorted(cap) if len(cap[c]) >= len(span) * .9 and c in self.daily[t] and not caution(self.daily[t][c])]
        liquid = set(sorted(ok, key=lambda c: -amt[c])[:int(len(ok) * .85)])
        o = [c for c in sorted(ok, key=lambda c: -sum(cap[c]) / len(cap[c])) if c in liquid]
        top = o[:int(size * .9)]
        stay = [c for c in o[int(size * .9):int(size * 1.1)] if c in old]
        return sorted((top + stay + [c for c in o[int(size * .9):] if c not in stay])[:size])


class Bars:
    """종목별 하루 시세. 연구 자료(seed)의 원본 시세에 사이트가 받은 시세를 이어 붙인다"""

    def __init__(self, data, daily, seed, index=None):
        last = seed["days"][-1]
        site = [i for i, d in enumerate(data["dates"]) if d > last]
        if data["dates"][0] > last:  # 사이트 시세만으로 1년이 넘으면 연구 자료는 쓰지 않는다
            seed = {"days": [], "kospi": [], "kosdaq": [], "rows": {}}
        self.old, self.daily, self.site = seed["rows"], daily, site
        self.days = seed["days"] + [data["dates"][i] for i in site]
        self.ix = [seed[k] + [data[k][i] for i in site] for k in ("kospi", "kosdaq")]
        self.index = index or {}
        self.odd = {data["dates"].index(d) for d in (*data["partial"], *data["restored"]) if d > last}
        self.whole = [True] * len(seed["days"]) + [bool(daily[i]) and i not in self.odd for i in site]
        self.memo = {}

    def bench(self, m, t, part):
        """비교 지수가 t일에 몇 배가 됐는지. day 전날 종가→종가, open 전날 종가→시가, rest 시가→종가. 코스피200 지수를 모르는 날은 코스피로 대신한다"""
        day, gap = self.ix[m][t] / self.ix[m][t - 1], 1  # 시가를 모르면 전날 종가로 본다
        for k in ("ks200", "kospi") if m == 0 else ("kosdaq",):
            x, y = (self.index.get(k, {}).get(self.days[i], (0, 0)) for i in (t - 1, t))
            if x[1] and y[1]:
                day, gap = y[1] / x[1], (y[0] or x[1]) / x[1]
                break
        return {"day": day, "open": gap, "rest": day / gap}[part]

    def level(self, m, t, n):
        """t일까지 n거래일의 비교 지수 종가. 코스피200 지수를 모르는 날은 코스피가 움직인 만큼 움직였다고 본다"""
        x, span, ix = self.index.get("ks200" if m == 0 else "kosdaq", {}), range(t - n + 1, t + 1), self.ix[m]
        know = {i: x[self.days[i]][1] for i in span if x.get(self.days[i], (0, 0))[1]}
        by = {i: min(know, key=lambda j: (abs(j - i), j)) for i in span} if know else {}
        return [know[by[i]] * ix[i] / ix[by[i]] if know else ix[i] for i in span]

    def rows(self, c):
        """[시가, 고가, 저가, 종가, 기준가, 거래량, 거래대금, 시가총액]. 모르는 값은 None"""
        n = len(self.days) - len(self.site)
        out = [x and [*x[:4], x[3] - x[4], x[5], x[6] * 1e4, x[3] * x[7]] or None for x in self.old.get(c, [0] * n)]
        for i in self.site:
            r = self.daily[i] and self.daily[i].get(c)
            x = r and num(r["Close"]) > 0 and [num(r[k]) for k in ("Open", "High", "Low", "Close", "Close", "Volume", "Amount", "Marcap")] or None
            if x:
                x[4] -= num(r["Changes"])
            if i in self.odd:  # 장중에 받은 날과 빠진 날: 종가는 다음 거래일의 기준가로 채우고 거래량 등은 비워 둔다
                q = i + 1 < len(self.daily) and self.daily[i + 1] and self.daily[i + 1].get(c)
                close = q and num(q["Close"]) - num(q["Changes"]) or x and x[3]
                if x and close and abs(close / x[3] - 1) > .35:  # 다음 날 액면분할 등으로 기준가가 바뀐 종목
                    close = x[3]
                x = close and [x and x[0], None, None, close, x and x[4], None, None, x and x[7] * close / x[3]] or None
            out.append(x)
        return out

    def stock(self, c, m):
        """기준가로 이어 붙인 가격과 하루 수익률. 거래가 없던 날은 앞 가격을 이어 쓴다"""
        if c in self.memo:
            return self.memo[c]
        s = {k: [] for k in ("F", "O", "H", "L", "V", "A", "M", "r", "x", "on", "it", "clv", "has")}
        last, ix = None, self.ix[m]
        for i, x in enumerate(self.rows(c)):
            before = last
            if x:
                last = last * (x[3] / x[4] if x[4] and x[4] > 0 else 1) if last else x[3]
                k = last / x[3]
                O, H, L = (v * k if v and v > 0 else None for v in x[:3])
                r = last / before - 1 if before else None
            else:
                O = H = L = r = None
            P = O or last
            on, it = math.log(P / before) if x and before else None, math.log(last / P) if x else None
            if x and (abs(on or 0) > .4 or abs(it) > .6):  # 자료 오류로 보이는 값
                on = it = None
            known = x and x[5] is not None
            clv = None if not known else ((last - L) - (H - last)) / (H - L) if H and L and H > L else 0.0
            for key, v in zip(s, (last, P, H, L, x and x[5], x and (x[6] if known else None), x and x[7], r,
                                  r - (ix[i] / ix[i - 1] - 1) if r is not None and i else None, on, it, clv, bool(x))):
                s[key].append(v)
        self.memo[c] = s
        return s


def signals(s, ix, t):
    """t일 종가까지로 계산한 신호 79가지. research/daily.py의 signals()와 같은 계산이다"""
    F, r, x, A, M, f = s["F"], s["r"], s["x"], s["A"], s["M"], {}

    def mean_of(v, w):  # 값이 80% 이상 있어야 한다
        v = [q for q in v if q is not None]
        return sum(v) / len(v) if len(v) >= w * .8 else None

    def std_of(v, w):
        m = mean_of(v, w)
        return None if m is None else math.sqrt(max(mean_of([q if q is None else q * q for q in v], w) - m * m, 0))
    win = lambda a, w, z=0: a[max(0, t + 1 - z - w):t + 1 - z]  # z일 전까지 w일
    mean = lambda a, w, z=0: mean_of(win(a, w, z), w)
    std = lambda a, w, z=0: std_of(win(a, w, z), w)
    div = lambda a, b: None if a is None or not b else a / b
    back = lambda a, k: a[t - k] if t >= k else None

    def far(a, w, best):
        v = [q for q in win(a, w) if q is not None]
        return best(v) if len(v) >= int(w * .8) else None
    for a, z in ((250, 20), (120, 20), (250, 0), (120, 0), (60, 0), (20, 0), (10, 0), (5, 0), (3, 0), (2, 0), (1, 0)):
        q = div(back(F, z), back(F, a))
        f[f"m{a}_{z}"] = q and q - 1
    for w in (250, 120, 60, 20):
        f[f"hi{w}"] = div(F[t], far(F, w, max))
    for w in (60, 20, 10):
        f[f"lo{w}"] = div(F[t], far(F, w, min))
    for k, a, z in (("mad", 20, 200), ("mad2", 60, 250)):
        q = div(mean(F, a), mean(F, z))
        f[k] = q and q - 1
    for w in (120, 250):
        v = [(i, math.log(p)) for i, p in enumerate(win(F, w)) if p]
        n = len(v)
        if n >= w * .8:
            mt, my = sum(i for i, _ in v) / n, sum(p for _, p in v) / n
            ty, tt, yy = sum((i - mt) * (p - my) for i, p in v), sum((i - mt) ** 2 for i, _ in v), sum((p - my) ** 2 for _, p in v)
            f[f"clen{w}"] = ty / tt * 250 * ty * ty / (tt * yy) if yy > 0 else None
    for w in (60, 120, 250):
        f[f"win{w}"] = mean_of([None if q is None else float(q > 0) for q in win(x, w)], w)
    for a, z in ((250, 20), (120, 0), (120, 20)):
        f[f"irm{a}_{z}"] = div(mean(x, a - z, z), std(x, a - z, z))
    for w in (20, 60, 120, 250):
        f[f"vol{w}"] = std(r, w)
    f["ivol60"], f["ivol250"] = std(x, 60), std(x, 250)
    f["max20"], f["max60"] = (max(q or 0 for q in win(r, w)) for w in (20, 60))
    v = win(r, 120)
    q = mean_of([None if a is None else min(a, 0) ** 2 for a in v], 120)
    f["dvol120"] = None if q is None else math.sqrt(q)
    m, sd = mean(r, 120), std(r, 120)
    if sd:
        f["skew120"] = (mean_of([a and a ** 3 for a in v], 120) - 3 * m * mean_of([a and a * a for a in v], 120) + 2 * m ** 3) / sd ** 3
    v, mk = win(r, 250), [ix[i] / ix[i - 1] - 1 for i in range(t - 249, t + 1)]
    mi, m = sum(mk) / 250, mean(r, 250)
    if m is not None:
        f["beta250"] = (mean_of([None if a is None else a * i for a, i in zip(v, mk)], 250) - m * mi) / (sum(i * i for i in mk) / 250 - mi * mi)
    rng = [(h - l) / p if h and l else None for h, l, p in zip(win(s["H"], 60), win(s["L"], 60), win(F, 60))]
    f["rng20"], f["rng5"] = mean_of(rng[-20:], 20), div(mean_of(rng[-5:], 5), mean_of(rng, 60))
    f["z1"], f["z5"], f["vs5"] = div(r[t], f["vol60"]), div(f["m5_0"], f["vol60"]), div(std(r, 5), f["vol60"])
    q = div(back(F, 5), back(F, 20))
    f["acc"] = None if q is None or f["m5_0"] is None else f["m5_0"] - (q - 1) / 3
    a20, a60, a250 = mean(A, 20), mean(A, 60), mean(A, 250)
    f["amt20"], f["turn20"], f["turn60"], f["turn250"] = a20, div(a20, M[t]), div(a60, M[t]), div(a250, M[t])
    f["dturn"], f["dturn5"], f["av1"], f["av5"] = div(a20, a250), div(mean(A, 5), a60), div(A[t], a20), div(mean(A, 5), a20)
    f["illq"] = mean_of([None if a is None or b is None else abs(a) / max(b, 1e6) for a, b in zip(win(r, 60), win(A, 60))], 60)
    for w in (5, 20, 60):
        up = mean_of([None if b is None else b if a and a > 0 else 0 for a, b in zip(win(r, w), win(A, w))], w)
        f[f"updn{w}"] = div(up, mean(A, w))
    la, v = [], win(r, 60)
    for i in range(max(0, t - 59), t + 1):  # 그날 거래대금 / 그날까지 60일 평균
        q = mean_of(A[max(0, i - 59):i + 1], 60)
        la.append(math.log(max(A[i], 1e6) / q) if q and A[i] is not None else None)
    p, q = std_of(la, 60), std_of(v, 60)
    if p and q:
        both = mean_of([None if a is None or b is None else a * b for a, b in zip(la, v)], 60)
        f["pvc60"] = None if both is None else (both - mean_of(la, 60) * mean_of(v, 60)) / (p * q)
    f["cap"], f["cap250"] = M[t], back(M, 250)
    for w in (120, 250):
        a, b = div(M[t], back(M, w)), div(F[t], back(F, w))
        f[f"iss{w}"] = round(math.log(a) - math.log(b), 4) if a and b else None
    for w in (5, 20, 60, 120, 250):
        f[f"on{w}"], f[f"in{w}"] = mean(s["on"], w), mean(s["it"], w)
    for w in (5, 20, 60):
        f[f"clv{w}"] = mean(s["clv"], w)
    f["on1"], f["in1"], f["clv1"] = (None if q is None else round(q, 6) for q in (s["on"][t], s["it"][t], s["clv"][t]))
    f["gap_ex"] = div(std(s["on"], 60), std(s["it"], 60))
    return f


def near(S, t):
    """비슷한 종목과의 비교 {종목: 신호 10가지}. 지수를 뺀 하루 수익률이 최근 250일 동안 가장 비슷하게 움직인 10종목(두 시장의 편입 종목 가운데)을
    찾아, 그 종목들의 평균 상승률(n)과 그것보다 더 오른 정도(d)를 잰다. research/daily.py의 near()와 같은 계산이다"""
    Z, up = {}, {}
    for c, s in S.items():
        x = s["x"][max(0, t - 249):t + 1]
        if s["has"][t] and len(x) == 250 and sum(q is not None for q in x) >= 200:
            x = [max(-.3, min(.3, q or 0)) for q in x]
            m = sum(x) / 250
            x = [q - m for q in x]
            k = math.sqrt(dot(x, x)) + 1e-12
            Z[c] = [q / k for q in x]
            up[c] = [s["F"][t - z] / s["F"][t - a] - 1 if s["F"][t - z] and s["F"][t - a] else None for a, z in SPAN]
    if len(Z) < 60:
        return {}
    names, like, out = list(Z), {c: [] for c in Z}, {}
    for i, c in enumerate(names):
        for d in names[:i]:
            q = dot(Z[c], Z[d])
            like[c].append((q, d))
            like[d].append((q, c))
    for c in names:
        peer, out[c] = [d for _, d in heapq.nlargest(10, like[c])], {}
        for k, (a, z) in enumerate(SPAN):
            v = [up[d][k] for d in peer if up[d][k] is not None]
            n = sum(v) / len(v) if v else None
            out[c][f"n{a}_{z}"], out[c][f"d{a}_{z}"] = n, None if n is None or up[c][k] is None else up[c][k] - n
    return out


def place(vals):
    """순위 0~250. 같은 값은 평균 순위, 값이 없으면 한가운데. 연구 자료와 같은 정밀도(32비트)로 견준다"""
    vals = [q if q is None else array("f", [q])[0] for q in vals]
    v = sorted(q for q in vals if q is not None)
    if len(v) < 30:
        return [125] * len(vals)
    return [125 if q is None else round(250 * ((bisect.bisect_left(v, q) + bisect.bisect_right(v, q) - 1) / 2 / (len(v) - 1))) for q in vals]


def even(v):
    """평균 0, 표준편차 1로 바꾸고 표준편차도 돌려준다"""
    m, s = sum(v) / len(v), st.pstdev(v)
    return [(q - m) / s for q in v], s


def score(X, model):
    """순위 표(종목 x 신호) → 총점, 그리고 총점을 주제별로 나눈 값 (모두 편입 종목 평균 대비)"""
    n, names = len(X), model["names"]
    part = [[0.0] * len(names) for _ in X]
    learned = [0.0] * n
    for m in model["models"]:
        F, T, L, R, V, leaf, why, raw = m["f"], m["t"], m["l"], m["r"], m["v"], m["leaf"], [], []
        for x in X:
            c, s = [0.0] * len(names), 0.0
            for q in m["root"]:
                while q >= 0:
                    now, k = V[q], F[q]
                    q = L[q] if x[k] <= T[q] else R[q]
                    c[k] += (V[q] if q >= 0 else leaf[~q]) - now  # 갈림길마다 점수가 얼마나 달라졌는지
                s += leaf[~q]
            raw.append(s)
            why.append(c)
        z, sd = even(raw)
        for i in range(n):
            learned[i] += z[i]
            for k, v in enumerate(why[i]):
                part[i][k] += v / sd
    learned, sd = even(learned)
    trend = [names.index(k) for k in model["trend"]]
    T, sd2 = even([sum(x[k] for k in trend) for x in X])
    for i, x in enumerate(X):
        part[i] = [v / sd for v in part[i]]
        for k in trend:
            part[i][k] += model["trend_w"] * x[k] / sd2
    theme = [[names.index(k) for k in v] for v in model["themes"].values()]
    why = [[sum(p[k] for k in t) for t in theme] for p in part]
    mid = [sum(v) / n for v in zip(*why)]
    total, sd = even([a + model["trend_w"] * b for a, b in zip(learned, T)])  # 총점도 평균 0, 표준편차 1로 (가산점의 단위)
    return total, [[(a - b) / sd for a, b in zip(v, mid)] for v in why]


def mood(v, days):
    """시장 상황: 지수가 여러 평균(20·40·60·80·120일) 가운데 몇 개 위에 있나. 모두 위면 1, 모두 아래면 -1"""
    mean = [sum(v[-w:]) / w for w in days]
    return sum((v[-1] > m) - (v[-1] < m) for m in mean) / len(days)


def strong(S, t):
    """최근 강세 [(평균 0, 표준편차 1로 바꾼 점수, 한 달 등락률)]. 하루 변동에 견준 한 달 상승률, 20일·60일 평균보다 위인 정도, 한 달 최저가에서
    오른 정도를 편입 종목 안의 순위로 바꿔 더한다. research/daily.py의 strength()와 같은 계산이다"""
    v, short = [], lambda q: q if q is None else array("f", [q])[0]  # 같은 값이 계산 오차로 달라 보이지 않게 32비트로 견준다
    for s in S:
        F = s["F"]
        got = lambda w: [q for q in F[max(0, t + 1 - w):t + 1] if q is not None]
        day = [F[i] / F[i - 1] - 1 for i in range(max(1, t - 59), t + 1) if F[i] and F[i - 1]]
        month = F[t] / F[t - 20] - 1 if t >= 20 and F[t - 20] else None
        a, b, sd = got(20), got(60), st.pstdev(day) if len(day) >= 48 else 0
        v.append((*map(short, (month / sd if month is not None and sd else None, F[t] * len(a) / sum(a) if len(a) >= 16 else None,
                               F[t] * len(b) / sum(b) if len(b) >= 48 else None, F[t] / min(a) if len(a) >= 16 else None)), month))
    total = [0.0] * len(S)
    for k in range(4):
        q = sorted(x[k] for x in v if x[k] is not None)
        r = [.5 if x[k] is None else (bisect.bisect_left(q, x[k]) + bisect.bisect_right(q, x[k]) - 1) / 2 / max(len(q) - 1, 1) for x in v]
        total = [a + b for a, b in zip(total, even(r)[0])]
    return list(zip(even(total)[0], [x[4] for x in v]))


class Fund:
    """한 지수의 다섯 종목. b: 기록에 남는 상태 {v: {종목: 금액}, cash, in, out, nav, at: {종목: 산 날과 그 뒤 등락}, ...}"""

    def __init__(self, seg, bars, model):
        self.seg, self.m, self.bars, self.model = seg, SEG[seg][0], bars, model

    def ready(self, t, members):
        """편입 종목 대부분의 시세가 들어왔는지"""
        return sum(bool(self.bars.stock(c, self.m)["V"][t]) for c in members) >= len(members) * .8

    def rank(self, t, members, row, peer):
        """t일 점수 [(종목, 총점, 주제별 점수, 한 달에 너무 올랐는지)]와 시장 상황(-1~1). 가산점을 더하기 전이다"""
        S = {c: self.bars.stock(c, self.m) for c in sorted(members)}
        ok = [c for c, s in S.items() if s["M"][t] and s["V"][t] and c in row and not caution(row[c]) and sum(s["has"][:t + 1]) >= 120]
        f = [signals(S[c], self.bars.ix[self.m], t) | peer.get(c, {}) for c in ok]
        X = list(zip(*(place([q.get(k) for q in f]) for k in self.model["names"])))
        total, why = score(X, self.model)
        w, up = self.model["mood"], strong([S[c] for c in ok], t)
        q = mood(self.bars.level(self.m, t, w["days"][-1]), w["days"])
        add = [q * w["up" if q > 0 else "down"] * a for a, _ in up]  # 좋은 시장이면 최근 강한 종목에, 나쁜 시장이면 눌린 종목에
        total, sd = even([a + b for a, b in zip(total, add)])
        return [(c, total[i], [v / sd for v in (*why[i], add[i])], (up[i][1] or 0) > w["hot"]) for i, c in enumerate(ok)], q

    def move(self, b, t, whole):
        """어제 정한 대로 t일 시가에 사고팔고 t일 종가로 평가한다. 시세가 온전하지 않은 날은 바꾸지 않고 다음 날로 미룬다"""
        q = {c: self.bars.stock(c, self.m) for c in {*b["v"], *b["in"]}}
        old, v, half, held = sum(b["v"].values()) + b["cash"], b["v"], self.model["cost"] / 2, bool(b["v"])
        if whole:
            def can(c, up):  # 상한가 잠김이면 못 사고 하한가 잠김이면 못 판다. 열흘 동안 시세가 없으면(상장폐지·합병) 마지막 가격에 정리한다
                s = q[c]
                if not up and not any(s["has"][max(0, t - 9):t + 1]):
                    return True
                one = not (s["H"][t] and s["L"][t] and s["H"][t] > s["L"][t])
                return bool(s["V"][t]) and not (one and (s["O"][t] > s["F"][t - 1] if up else s["O"][t] < s["F"][t - 1]))
            self.drift(b, q, t, "open")
            for c in [c for c in b["out"] if can(c, 0)]:
                b["cash"] += v.pop(c) * (1 - half)
                a = b["at"].pop(c)
                b["done"].append({"c": c, "d": a["d"], "x": self.bars.days[t], "r": round((a["g"] - 1 - 2 * half) * 100, 2), "i": round((a["h"] - 1) * 100, 2)})
            room = self.model["n"] - len(v)
            new = [c for c in b["in"] if can(c, 1)][:max(room, 0)]
            g = b["cash"] / max(room, 1)  # 남은 돈을 빈 자리에 똑같이 나눈다
            for c in new:
                v[c] = g * (1 - half)
                b["cash"] -= g
                b["at"][c] = {"d": self.bars.days[t], "g": 1, "h": 1}
            if abs(b["cash"]) < 1e-9:
                b["cash"] = 0
            self.drift(b, q, t, "rest")
            b["in"], b["out"] = [], []
        else:
            self.drift(b, q, t, "day")
        _, nav, ix = b["nav"][-1]
        grow = self.bars.bench(self.m, t, "day" if held else "rest") if v else 1  # 처음 사는 날은 지수도 시가부터 센다
        b["nav"].append([self.bars.days[t], round(nav * (sum(v.values()) + b["cash"]) / old, 4), round(ix * grow, 4)])

    def drift(self, b, q, t, part):
        """open 전날 종가→시가, rest 시가→종가, day 전날 종가→종가만큼 평가 금액을 바꾼다"""
        for c in b["v"]:
            s = q[c]
            k = (s["O"] if part == "open" else s["F"])[t] / (s["O"][t] if part == "rest" else s["F"][t - 1])
            b["v"][c] *= k
            b["at"][c]["g"] *= k
            b["at"][c]["h"] *= self.bars.bench(self.m, t, part)

    def decide(self, b, t, members, row, was, peer):
        """t일 종가로 순위를 다시 매겨 내일 시가에 사고팔 종목을 정한다. 화면에 보여줄 내용을 돌려준다. was: 하루 전 순위표"""
        n, plus = self.model["n"], self.model["bonus"]
        rows, q = self.rank(t, members, row, peer)
        o = sorted(rows, key=lambda x: -x[1] - (plus if x[0] in b["v"] else 0))
        hot = {x[0]: i + 1 for i, x in enumerate(o) if x[3] and x[0] not in b["v"]}  # 한 달에 너무 오른 새 종목은 맨 뒤로 {종목: 점수로 매긴 순위}
        o.sort(key=lambda x: x[0] in hot)
        top = [x[0] for x in o[:n]]
        b["in"], b["out"] = [c for c in top if c not in b["v"]], sorted(c for c in b["v"] if c not in top)
        b["log"].append({"d": self.bars.days[t], "in": b["in"], "out": b["out"], "top": top})
        worth, now = sum(b["v"].values()) + b["cash"], {"n": len(o), "in": b["in"], "out": b["out"], "at": {}, "mood": q, "hot": hot}
        now["all"] = {c: [i + 1, was.get(c, [None])[0], round(s, 2), *(round(v, 2) for v in why)] for i, (c, s, why, _) in enumerate(o)}
        for c, a in b["at"].items():  # 산 날, 그 뒤의 등락률(종목, 지수), 지금 비중
            now["at"][c] = [a["d"], round((a["g"] - 1) * 100, 2), round((a["h"] - 1) * 100, 2), round(100 * b["v"][c] / worth, 1)]
        return now


def review(rec, mk, t):
    """6월·12월 13일 이후 첫 갱신 때, 4월 말·10월 말까지의 자료로 편입 명단을 다시 만든다."""
    y = int(mk.days[t][:4])
    due = max(d for d in (f"{y - 1}-12-13", f"{y}-06-13", f"{y}-12-13") if d <= mk.days[t])
    if rec["from"] >= due:
        return
    end = due[:5] + ("05-01" if due[5:7] == "06" else "11-01")
    cut = [i for i, d in enumerate(mk.days) if d < end and mk.daily[i]]
    if len(cut) < 100:
        return
    rec["members"] = {k: mk.members(k, cut[-1], set(rec["members"][k])) for k in SEG}
    rec["from"] = mk.days[t]


def begin(start, old):
    """새 기록. start.json의 d일 종가로 처음 순위를 매기고, 다음 거래일 시가에 1~5위를 처음 산다"""
    d = start["d"]
    seg = {k: {"v": {}, "cash": 100, "in": [], "out": [], "nav": [[d, 100, 100]], "at": {}, "log": [], "done": []} for k in SEG}
    return {"v": VER, "live": d, "from": d, "members": start["members"], "last": None, "seg": seg, "old": old}


def complete(rec, d, bars, model):
    """d일의 시세가 온전하게 들어왔는지"""
    t = bars.days.index(d)
    return bars.whole[t] and all(Fund(k, bars, model).ready(t, rec["members"][k]) for k in SEG)


def step(rec, d, data, daily, bars, mk, model):
    """d일 종가까지 반영한다"""
    t, i, whole = bars.days.index(d), data["dates"].index(d), complete(rec, d, bars, model)
    fund = {k: Fund(k, bars, model) for k in SEG}
    if rec["last"]:
        for k, f in fund.items():
            f.move(rec["seg"][k], t, whole)
    if whole:
        review(rec, mk, i)
        row, was = next(daily[j] for j in range(i, -1, -1) if daily[j]), rec.get("now", {})
        peer = near({c: bars.stock(c, m) for k, (m, _) in SEG.items() for c in sorted(rec["members"][k])}, t)
        rec["now"] = {"d": d} | {k: f.decide(rec["seg"][k], t, rec["members"][k], row, was.get(k, {}).get("all", {}), peer) for k, f in fund.items()}
    rec["last"] = d


def advance(rec, data, daily, index, model):
    """아직 반영하지 않은 거래일을 차례로 계산한 기록을 돌려준다"""
    start = read(os.path.join(RESEARCH, "start.json"))
    if rec.get("v") != VER:  # 예전 방식으로 남긴 기록은 그대로 보관
        rec = begin(start, {k: v for k, v in rec.items() if k != "now"})
    todo = [d for d in data["dates"] if d > (rec["last"] or "") and d >= start["d"]]
    if todo:
        bars, mk = Bars(data, daily, read(os.path.join(RESEARCH, "seed.json.gz")), index), Market(data, daily)
        if not complete(rec, todo[-1], bars, model):  # 앞선 날들의 종가도 마지막 날의 기준가로 확인하므로 함께 미룬다
            raise RuntimeError(f"{todo[-1]} 시세가 덜 들어왔습니다")
        for d in todo:
            step(rec, d, data, daily, bars, mk, model)
        rec["now"]["risk"], rec["now"]["n"] = mk.risk(data["dates"].index(todo[-1]))
    return rec


def update(data, daily, index=None):
    """index: {"kospi"|"kosdaq"|"ks200": {날짜: (시가, 종가)}}. 후보가 어느 날 종가로 계산됐는지 돌려준다"""
    load = lambda: read(RECORD) if os.path.exists(RECORD) else {}
    rec, model = load(), read(os.path.join(RESEARCH, "model.json"))
    if not data["provisional"]:  # 장중 잠정치로는 뽑지도, 성적을 매기지도 않는다
        try:
            rec = advance(rec, data, daily, index, model)
        except Exception as e:  # 하루치를 못 해도 앞서 계산한 후보는 계속 보여주고, 다음 갱신 때 다시 한다
            print(f"::warning::후보 계산을 다음 갱신으로 미룹니다: {type(e).__name__} {e}", file=sys.stderr)
            rec = load()
    if rec.get("v") != VER:
        return None
    if rec != load():
        write(RECORD, rec, separators=(",", ":"))
    seg = {k: {"log": b["log"][-60:], "nav": b["nav"], "done": b["done"][-300:]} for k, b in rec["seg"].items()}
    write(OUT, {"v": VER, "now": rec["now"], "live": rec["live"], "since": rec["from"], "members": rec["members"], "seg": seg, "themes": [*model["themes"], "시장 상황"],
                "n": model["n"], "bonus": model["bonus"], "mood": model["mood"], "study": read(os.path.join(RESEARCH, "daily.json")),
                "risk": read(os.path.join(RESEARCH, "history.json"))["methods"]["risk"]}, separators=(",", ":"))
    return rec["now"]["d"]
