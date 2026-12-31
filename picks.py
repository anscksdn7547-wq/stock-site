"""후보 찾기: 코스피200·코스닥150 안에서 매일 새로 계산하는 추천 목록. 공식을 만들고 검증한 과정은 research/daily.py

- 신호 57가지를 편입 종목 안의 순위(0~250)로 바꾸고, 과거에서 배운 결정 나무 24묶음의 점수에 1년 추세 점수를 절반 비중으로 더한다
- 총점 10위 안에 들면 다음 거래일 시가부터 추천, 30위 밖으로 밀리면 다음 거래일 시가에 추천 종료. 비중은 똑같이 나눈다
- 코스피200은 시가총액 1·2위를 지수 비중만큼(한 종목 최대 10%) 늘 함께 담고 순위에서는 뺀다
- 장이 끝나고 종가가 확정될 때마다 다시 계산한다. 갱신을 거른 날이 있으면 빠진 날부터 차례로 계산한다
- record/record.json: 날마다 들어오고 나간 종목과 성적 (records 브랜치). 한 번 남긴 날은 고치지 않는다
- site/picks.json: 화면에 보여줄 요약
공식의 숫자는 research/model.json 에 있다. 여기서 계산 방법을 바꾸면 research/daily.json 의 과거 성적과 맞지 않게 된다.
"""
import bisect
import gzip
import json
import math
import os
import statistics as st
import sys
from array import array

HERE = os.path.dirname(os.path.abspath(__file__))
RECORD = os.path.join(HERE, "record", "record.json")
RESEARCH = os.path.join(HERE, "research")
OUT = os.path.join(HERE, "site", "picks.json")
SEG = {"k200": (0, 200), "q150": (1, 150)}  # 시장, 편입 수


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
    """t일 종가까지로 계산한 신호 57가지. research/daily.py의 signals()와 같은 계산이다"""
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

    def high(a, w):
        v = [q for q in win(a, w) if q is not None]
        return max(v) if len(v) >= int(w * .8) else None
    for a, z in ((250, 20), (120, 20), (250, 0), (120, 0), (60, 0), (20, 0), (5, 0)):
        q = div(back(F, z), back(F, a))
        f[f"m{a}_{z}"] = q and q - 1
    for w in (250, 120, 60):
        f[f"hi{w}"] = div(F[t], high(F, w))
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
    f["rng20"] = mean_of([(h - l) / p if h and l else None for h, l, p in zip(win(s["H"], 20), win(s["L"], 20), win(F, 20))], 20)
    a20, a60, a250 = mean(A, 20), mean(A, 60), mean(A, 250)
    f["amt20"], f["turn20"], f["turn60"], f["turn250"] = a20, div(a20, M[t]), div(a60, M[t]), div(a250, M[t])
    f["dturn"], f["dturn5"] = div(a20, a250), div(mean(A, 5), a60)
    f["illq"] = mean_of([None if a is None or b is None else abs(a) / max(b, 1e6) for a, b in zip(win(r, 60), win(A, 60))], 60)
    for w in (20, 60):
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
    for w in (20, 60, 120, 250):
        f[f"on{w}"], f[f"in{w}"] = mean(s["on"], w), mean(s["it"], w)
    f["clv20"], f["clv60"] = mean(s["clv"], 20), mean(s["clv"], 60)
    f["gap_ex"] = div(std(s["on"], 60), std(s["it"], 60))
    return f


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
    return [a + model["trend_w"] * b for a, b in zip(learned, T)], [[a - b for a, b in zip(v, mid)] for v in why]


class Fund:
    """한 지수의 추천 목록. b: 기록에 남는 상태 {v: {종목: 금액}, cash, k, nav, at: {종목: 추천 시작}, ...}"""

    def __init__(self, seg, bars, model):
        self.seg, self.m, self.bars, self.model = seg, SEG[seg][0], bars, model

    def ready(self, t, members):
        """편입 종목 대부분의 시세가 들어왔는지"""
        return sum(bool(self.bars.stock(c, self.m)["V"][t]) for c in members) >= len(members) * .8

    def rank(self, t, members, row):
        """t일 순위 [(종목, 총점, 주제별 점수)]와 늘 담는 초대형 종목 {종목: 비중}"""
        S = {c: self.bars.stock(c, self.m) for c in sorted(members)}
        cap = {c: s["M"][t] for c, s in S.items() if s["M"][t]}
        ok = [c for c in cap if S[c]["V"][t] and c in row and not caution(row[c]) and sum(S[c]["has"][:t + 1]) >= 120]
        f = [signals(S[c], self.bars.ix[self.m], t) for c in ok]
        X = list(zip(*(place([q.get(k) for q in f]) for k in self.model["names"])))
        total, why = score(X, self.model)
        core = {c: min(cap[c] / sum(cap.values()), self.model["cap"]) for c in sorted(cap, key=lambda c: -cap[c])[:self.model["core"][self.seg]]}
        o = sorted((i for i in range(len(ok)) if ok[i] not in core), key=lambda i: -total[i])
        return [(ok[i], total[i], why[i]) for i in o], core

    def move(self, b, t, whole):
        """어제 정한 대로 t일 시가에 바꾸고 t일 종가로 평가한다. 시세가 온전하지 않은 날은 바꾸지 않고 다음 날로 미룬다"""
        q = {c: self.bars.stock(c, self.m) for c in {*b["v"], *b["in"], *b["core"]}}
        old, v, half = sum(b["v"].values()) + b["cash"], b["v"], self.model["cost"] / 2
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
            new = [c for c in b["in"] if c not in v and can(c, 1)]
            free, V, n = [c for c in v if can(c, 0) and can(c, 1)], sum(v.values()) + b["cash"], len(v) + len(new)
            have = sum(v[c] for c in free)
            if n and b["k"] % self.model["even"] == 0:  # 모두 같은 비중으로
                if free or new:
                    g = (b["cash"] + have) / (len(free) + len(new))
                    d = sum(abs(v[c] - g) for c in free) + g * len(new)
                    v |= {c: g * (1 - d * half / (b["cash"] + have)) for c in (*free, *new)}
                    b["cash"] = 0
            elif n:
                g = V / n
                if g * len(new) > b["cash"] and have > 0:  # 새 종목 살 돈이 모자라면 가진 종목을 조금씩 판다
                    x = min(g * len(new) - b["cash"], have * .9)
                    v |= {c: v[c] * (1 - x / have) for c in free}
                    b["cash"] += x * (1 - half)
                    have -= x
                if new:
                    g = min(b["cash"] / len(new), g)
                    v |= {c: g * (1 - half) for c in new}
                    b["cash"] -= g * len(new)
                if b["cash"] > 1e-9 and have > 0:  # 남으면 가진 종목에 나눠 산다
                    v |= {c: v[c] * (1 + b["cash"] / have * (1 - half)) for c in free}
                    b["cash"] = 0
            b["at"] |= {c: {"d": self.bars.days[t], "g": 1, "h": 1} for c in new}
            self.drift(b, q, t, "rest")
            b["k"] += 1
            b["in"], b["out"] = [], []
        else:
            self.drift(b, q, t, "day")
        w = sum(b["core"].values())
        r = sum(w_ * (q[c]["F"][t] / q[c]["F"][t - 1] - 1) for c, w_ in b["core"].items())
        _, nav, ix = b["nav"][-1]
        b["nav"].append([self.bars.days[t], round(nav * (1 + r + (1 - w) * ((sum(v.values()) + b["cash"]) / old - 1)), 4), round(ix * self.bars.bench(self.m, t, "day"), 4)])

    def drift(self, b, q, t, part):
        """open 전날 종가→시가, rest 시가→종가, day 전날 종가→종가만큼 평가 금액을 바꾼다"""
        for c in b["v"]:
            s = q[c]
            k = (s["O"] if part == "open" else s["F"])[t] / (s["O"][t] if part == "rest" else s["F"][t - 1])
            b["v"][c] *= k
            b["at"][c]["g"] *= k
            b["at"][c]["h"] *= self.bars.bench(self.m, t, part)

    def decide(self, b, t, members, row, was):
        """t일 종가로 순위를 다시 매겨 내일 시가에 넣고 뺄 종목을 정한다. 화면에 보여줄 내용을 돌려준다. was: 하루 전 순위표"""
        o, b["core"] = self.rank(t, members, row)
        at = {c: i + 1 for i, (c, _, _) in enumerate(o)}
        b["in"] = [c for c, _, _ in o[:self.model["in"]] if c not in b["v"]]
        b["out"] = sorted(c for c in b["v"] if at.get(c, 10 ** 6) > self.model["out"])
        b["log"].append({"d": self.bars.days[t], "in": b["in"], "out": b["out"], "n": len(b["v"]) + len(b["in"]) - len(b["out"]), "top": [c for c, _, _ in o[:3]]})
        n, w = b["log"][-1]["n"], 1 - sum(b["core"].values())
        now = {"n": len(o), "core": {c: round(v * 100, 2) for c, v in b["core"].items()}, "each": round(w / n * 100, 2) if n else 0,
               "in": b["in"], "out": b["out"], "at": {},
               "all": {c: [i + 1, was.get(c, [None])[0], round(s, 2), *(round(v, 2) for v in why)] for i, (c, s, why) in enumerate(o)}}
        for c, a in b["at"].items():  # 추천을 시작한 날, 그 뒤의 등락률(종목, 지수)
            now["at"][c] = [a["d"], round((a["g"] - 1) * 100, 2), round((a["h"] - 1) * 100, 2)]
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
    """새 기록. 공식을 확정하기 전 한 달의 목록은 같은 공식으로 거슬러 계산한다. start.json의 hold: 그 첫날에 담고 있던 종목"""
    d = start["d"]
    seg = {k: {"v": {c: 100 / len(h) for c in h}, "cash": 0, "k": 1, "core": {}, "in": [], "out": [], "nav": [[d, 100, 100]],
               "at": {c: {"d": d, "g": 1, "h": 1} for c in h}, "log": [], "done": []} for k, h in start["hold"].items()}
    return {"v": 4, "live": start["live"], "from": start["from"], "members": start["members"], "last": None, "seg": seg, "old": old}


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
        if d == rec["live"]:  # 실제 기록은 여기서 시작한다. 거슬러 계산한 성적은 지우고 이날 종가부터 다시 센다
            for b in rec["seg"].values():
                b |= {"nav": [[d, 100, 100]], "at": {c: {"d": d, "g": 1, "h": 1} for c in b["at"]}, "done": []}
        row, was = next(daily[j] for j in range(i, -1, -1) if daily[j]), rec.get("now", {})
        rec["now"] = {"d": d} | {k: f.decide(rec["seg"][k], t, rec["members"][k], row, was.get(k, {}).get("all", {})) for k, f in fund.items()}
    rec["last"] = d


def advance(rec, data, daily, index, model):
    """아직 반영하지 않은 거래일을 차례로 계산한 기록을 돌려준다"""
    start = read(os.path.join(RESEARCH, "start.json"))
    if rec.get("v") != 4:  # 예전 방식으로 남긴 기록은 그대로 보관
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
    if rec.get("v") != 4:
        return None
    if rec != load():
        write(RECORD, rec, separators=(",", ":"))
    seg = {k: {"log": b["log"][-60:], "nav": b["nav"], "done": b["done"][-200:]} for k, b in rec["seg"].items()}
    write(OUT, {"v": 4, "now": rec["now"], "live": rec["live"], "since": rec["from"], "members": rec["members"], "seg": seg, "themes": list(model["themes"]),
                "in": model["in"], "out": model["out"], "study": read(os.path.join(RESEARCH, "daily.json")),
                "risk": read(os.path.join(RESEARCH, "history.json"))["methods"]["risk"]}, separators=(",", ":"))
    return rec["now"]["d"]
