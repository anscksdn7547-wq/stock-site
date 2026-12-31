#!/usr/bin/env python3
"""코스피200·코스닥150 안에서 지수를 이기는 조건 찾기와 검증 (2000~2026). 결과: research/index350.json

준비: pip install pandas pyarrow        실행: python3 research/index350.py <자료를 둘 폴더>   (약 2분)
폴더에 미리 받아 둘 것: 1998~2026년 marcap-YYYY.parquet → mYYYY.parquet (FinanceData/marcap),
year_ks11·year_kq11·year_ks200/YYYY.csv → ks11-YYYY.csv 등 (FinanceData/fdr_krx_data_cache)

- 편입 명단: 과거 명단이 공개 자료에 없어 선정 방식대로 재현한다. 매년 4월 말과 10월 말까지의 6개월 평균 시가총액 순,
  거래대금 하위 15% 제외, 기존 종목은 정원의 110%까지 유지, 6월·12월 중순에 교체. 그 시점까지의 자료만 쓴다.
  재현한 코스피200의 하루 수익률은 실제 지수와 상관 0.997.
- 매매: 매달 마지막 거래일 종가로 고르고 다음 거래일 시가에 교체. 같은 비중, 교체한 만큼 왕복 0.4% 비용.
- walk: 해마다 그 전까지의 자료로만 조건을 고른(그때까지 가장 꾸준했던 5개 조합의 평균) 성적. 조건을 미리 알고 고른 효과가 없다.
- core: 코스피200은 시가총액 1·2위를 지수 비중만큼(한 종목 최대 10%) 담고 나머지를 고른 종목에 나눈다. 초대형주가 지수를 끌고 간 해에 지는 일을 줄인다.
- rule: 전체 기간을 보고 확정한 규칙의 성적. 과거에 맞춘 것이라 walk보다 좋게 나온다.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import backtest as b

HERE = os.path.dirname(os.path.abspath(__file__))
YEARS = range(1998, 2027)
COST, KEEP = .004, 1.5
SEG = {"k200": (0, 200, "ks200"), "q150": (1, 150, "kq11")}
RULE = {"k200": ("12개월", 20), "q150": ("신고가근접", 30)}
CORE = {"k200": 2, "q150": 0}  # 지수 비중만큼 늘 담는 시가총액 상위 종목 수
CAP = .10  # 그 종목들의 한 종목 최대 비중
SPANS = ((2000, 2004), (2005, 2008), (2009, 2013), (2014, 2017), (2018, 2022), (2023, 2026))
np.seterr(all="ignore")


def load(folder):
    """시장별 시가총액 320위 안에 든 적이 있는 종목만 읽는다 (메모리 절약)"""
    names, read = set(), pd.read_parquet
    for y in YEARS:
        d = read(f"{folder}/m{y}.parquet", columns=["Date", "Code", "Marcap", "MarketId"])
        d["Code"] = d.Code.str.zfill(6)
        d = d[d.MarketId.isin(["STK", "KSQ"]) & (d.Code.str[-1] == "0") & d.Date.isin(sorted(d.Date.unique())[::10])]
        names |= set(d.Code[d.groupby(["Date", "MarketId"]).Marcap.rank(ascending=False) <= 320])

    def some(path, columns=None):
        d = read(path, columns=columns)
        return d[d.Code.str.zfill(6).isin(names)]
    pd.read_parquet, b.YEARS = some, YEARS
    try:
        return b.panel(folder)
    finally:
        pd.read_parquet = read


def index(folder, days, name, col):
    x = pd.concat(pd.read_csv(f"{folder}/{name}-{y}.csv", encoding="utf-8-sig") for y in YEARS)
    x = x.assign(Date=x.Date.str[:10]).drop_duplicates("Date").set_index("Date").reindex(days)
    return pd.Series(np.where(x[col] > 0, x[col], x.Close).astype(float)).ffill().values


def membership(p, kosdaq):
    days, has = list(p["days"]), p["Close"] > 0
    cap, amt, cnt = (np.cumsum(np.nan_to_num(x).astype(float), 0) for x in (p["Marcap"], p["Amount"], has))
    out, cur = np.zeros(has.shape, np.int8), {0: set(), 1: set()}
    at = lambda s: int(np.searchsorted(days, s))
    ev = [(at(f"{y}-{a}"), at(f"{y}-{z}")) for y in YEARS for a, z in (("05-01", "06-13"), ("11-01", "12-13"))]
    ev = [e for e in ev if e[0] >= 120 and e[1] < len(days)]
    for i, (z, s) in enumerate(ev):
        a = max(0, z - 123)
        for m, size, _ in SEG.values():
            k = np.nonzero(has[z - 1] & (kosdaq[z - 1] == bool(m)) & ~p["bad"][z - 1] & (cnt[z - 1] - cnt[a] >= (z - a) * .9))[0]
            liquid = set(k[np.argsort(-(amt[z - 1] - amt[a])[k])[:int(len(k) * .85)]])
            o = [c for c in k[np.argsort(-(cap[z - 1] - cap[a])[k])] if c in liquid]
            top = o[:int(size * .9)]
            stay = [c for c in o[int(size * .9):int(size * 1.1)] if c in cur[m]]
            cur[m] = set((top + stay + [c for c in o[int(size * .9):] if c not in stay])[:size])
            out[s:ev[i + 1][1] if i + 1 < len(ev) else len(days), list(cur[m])] = m + 1
    return out


SCORES = {
    "지수형": lambda g: g("cap"), "3개월": lambda g: g("m60"), "6개월": lambda g: g("m120"), "12개월": lambda g: g("m12"),
    "6개월/변동": lambda g: g("m6v"), "신고가근접": lambda g: g("hi"), "추세종합": lambda g: g("m120") + g("m12") + g("hi"),
    "추세+저변동": lambda g: g("m120") + g("m12") + g("hi") - g("vol"), "저변동": lambda g: -g("vol"), "저과열": lambda g: -g("turn"),
    "추세+저과열": lambda g: g("m120") + g("m12") + g("hi") - g("turn"), "1개월반전": lambda g: -g("m20"),
    "추세+눌림": lambda g: g("m120") + g("m12") - g("m20"), "꾸준함": lambda g: g("win"),
}


class Segment:
    def __init__(self, p, mem, idx, kospi):
        use = np.nonzero(mem.any(0))[0]
        g = lambda k: p[k][:, use].astype("f8")
        F, C, self.M, A = g("full"), g("Close"), g("Marcap"), np.nan_to_num(g("Amount"))
        O = g("Open")
        self.F, self.O, self.codes = F, np.where(np.isfinite(O), O, F), p["codes"][use]
        self.lock = ~(g("High") > g("Low"))  # 하루 종일 한 가격이면 새로 살 수 없다
        self.ic, self.io, self.kospi, self.days = idx[0], idx[1], kospi, list(p["days"])
        day = C / b.shift(F, 1) - 1
        x = day - (self.ic / np.r_[np.nan, self.ic[:-1]] - 1)[:, None]
        vol = b.roll(day, 120, "std")
        f = {"cap": self.M, "vol": vol, "v60": b.roll(day, 60, "std"), "turn": pd.DataFrame(A).rolling(20).mean().values / self.M,
             "m20": F / b.shift(F, 20) - 1, "m60": F / b.shift(F, 60) - 1, "m120": F / b.shift(F, 120) - 1,
             "m12": b.shift(F, 20) / b.shift(F, 250) - 1, "hi": F / b.roll(F, 250, "max"),
             "win": b.roll(np.where(np.isfinite(x), x > 0, np.nan), 120, "mean")}
        f["m6v"] = f["m120"] / vol
        self.ok = mem[:, use] & (C > 0) & (g("Volume") > 0) & ~p["bad"][:, use] & (np.cumsum(np.isfinite(C), 0) >= 120)
        ym = [d[:7] for d in self.days]
        self.ends = [t for t in range(300, len(ym) - 1) if ym[t] != ym[t + 1]]
        self.f, self.memo = f, {}

    def rank(self, k, t):
        if (k, t) not in self.memo:
            a = self.f[k][t]
            r, i = np.full(len(a), np.nan), np.nonzero(self.ok[t] & np.isfinite(a))[0]
            r[i] = a[i].argsort(kind="stable").argsort() / max(1, len(i) - 1)
            self.memo[k, t] = r
        return self.memo[k, t]

    def choose(self, name, n, safe, t, hold):
        g = lambda k: self.rank(k, t)
        s = SCORES[name](g) if name else np.where(self.ok[t], 1., np.nan)
        if safe:
            s = np.where((g("v60") < .9) & (g("turn") < .9), s, np.nan)
        o = np.argsort(-np.where(np.isfinite(s), s, -np.inf), kind="stable")
        o = o[np.isfinite(s[o])]
        if not name:
            return list(o)
        old = set(hold)
        stay = [c for c in o[:int(n * KEEP)] if c in old][:n]
        return stay + [c for c in o if c not in old and not self.lock[t + 1][c]][:n - len(stay)]

    def run(self, name, n, safe=1, weights=("eq",), cost=COST, early=0, core=0, limit=CAP):
        """{비중: 달마다의 수익률}, 지수, 코스피, 교체율"""
        ends = [t - early for t in self.ends if t - early >= 300]
        hold, prev = [], {w: {} for w in weights}
        out, bm, ks, turn = {w: [] for w in weights}, [], [], []
        for t, nxt in zip(ends, ends[1:] + [len(self.days) - 2]):
            hold = self.choose(name, n, safe, t, hold)
            cap = np.where(self.ok[t], np.nan_to_num(self.M[t]), 0)
            top = np.argsort(-cap, kind="stable")[:core]
            big = np.minimum(cap[top] / cap.sum(), limit)
            c, e, z = np.r_[top, np.setdiff1d(hold, top)].astype(int), t + 1, nxt + 1
            r = self.O[z][c] / self.O[e][c] - 1
            for w in weights:
                v = self.M[t][c] ** {"eq": 0, "sqrt": .5, "cap": 1}[w]
                v[:core] = 0
                v = v / v.sum() * (1 - big.sum())
                v[:core] = big
                now = dict(zip(c, v))
                moved = sum(abs(now.get(k, 0) - prev[w].get(k, 0)) for k in set(now) | set(prev[w])) / 2
                out[w].append((v * r).sum() - moved * cost)
                v = v * (1 + r)
                prev[w] = dict(zip(c, v / v.sum()))
            turn.append(moved)
            bm.append(self.io[z] / self.io[e] - 1)
            ks.append(self.kospi[z] / self.kospi[e] - 1)
        self.year = np.array([int(self.days[t + 1][:4]) for t in ends])
        return {w: np.array(v) for w, v in out.items()}, np.array(bm), np.array(ks), np.array(turn)


def annual(r):
    return round(100 * (float(np.exp(np.log1p(r).mean() * 12)) - 1), 1)


def stat(r, bm, ks, year, a=2000, z=2100):
    s = (year >= a) & (year <= z)
    r, bm, ks, year = r[s], bm[s], ks[s], year[s]
    e, c = np.log1p(r) - np.log1p(bm), np.cumsum(np.log1p(r))
    years = {int(y): [round(100 * float(np.expm1(np.log1p(v[year == y]).sum())), 1) for v in (r, bm, ks)] for y in sorted(set(year))}
    return {"r": annual(r), "b": annual(bm), "ks": annual(ks), "t": round(float(e.mean() / e.std() * len(e) ** .5), 1),
            "won": sum(v[0] > v[1] for v in years.values()), "of": len(years),
            "dd": round(100 * (float(np.exp((c - np.maximum.accumulate(np.r_[0, c])[1:]).min())) - 1)), "years": years}


def study(seg, name, n, core):
    out = {"n": n, "core": core, "cap": CAP}
    r, bm, ks, turn = seg.run(name, n, core=core)
    year = seg.year
    out["rule"] = {**stat(r["eq"], bm, ks, year), "turn": round(100 * float(turn[year >= 2000].mean())),
                   "spans": [[a, z, *(annual(v[(year >= a) & (year <= z)]) for v in (r["eq"], bm, ks))] for a, z in SPANS]}
    # 조건을 흔들어도 유지되는가
    tests = {"비용을 두 배로": dict(cost=.008), "교체일을 5거래일 앞당김": dict(early=5), "교체일을 10거래일 앞당김": dict(early=10),
             "교체일을 15거래일 앞당김": dict(early=15), "10종목": dict(n=10), "20종목": dict(n=20), "30종목": dict(n=30), "40종목": dict(n=40),
             "위험 신호 종목 포함": dict(safe=0)}
    if core:
        tests["초대형 종목을 따로 담지 않음"] = dict(core=0)
        tests["초대형 종목 상한 5%"] = dict(limit=.05)
        tests["초대형 종목 상한 15%"] = dict(limit=.15)
        tests["초대형 종목 상한 없음"] = dict(limit=1)
    out["tests"] = {}
    for k, kw in tests.items():
        x = seg.run(name, kw.pop("n", n), **{"core": core, **kw})
        s = stat(x[0]["eq"], x[1], x[2], seg.year)
        out["tests"][k] = [s["r"], s["b"], s["won"], s["of"]]
    x = seg.run("", 0, safe=0)
    out["all"] = annual(x[0]["eq"][seg.year >= 2000])
    # 해마다 그 전까지의 자료로만 고르기
    grid = {}
    for k in SCORES:
        for m in (5, 10, 20, 30):
            for safe in (0, 1):
                for big in sorted({0, core}):
                    x = seg.run(k, m, safe, ("eq", "sqrt", "cap"), core=big)
                    grid.update({(k, m, safe, big, w): v for w, v in x[0].items()})
    keys, year = list(grid), seg.year
    X = np.stack([grid[k] for k in keys], 1)
    E = np.log1p(X) - np.log1p(bm)[:, None]
    walk = np.full(len(bm), np.nan)
    for y in range(2005, int(year.max()) + 1):
        e = E[(year < y) & (year >= 2000)]
        best = np.argsort(-e.mean(0) / e.std(0))[:5]
        walk[year == y] = X[year == y][:, best].mean(1)
    out["walk"] = {**stat(walk, bm, ks, year, 2005), "recent": [annual(v[year >= 2023]) for v in (walk, bm, ks)]}
    out["beat"] = round(100 * float(np.mean([annual(X[year >= 2000, i]) > annual(bm[year >= 2000]) for i in range(len(keys))])))
    return out


def prepare(folder):
    p = load(folder)
    days = list(p["days"])
    ix = {k: (index(folder, days, k, "Close"), index(folder, days, k, "Open")) for k in ("ks11", "ks200", "kq11")}
    mem = membership(p, np.isclose(p["index"], ix["kq11"][0][:, None]))
    return p, mem, {k: Segment(p, mem == m + 1, ix[i], ix["ks11"][1]) for k, (m, _, i) in SEG.items()}


def main(folder):
    p, mem, seg = prepare(folder)
    out = {"to": str(p["days"][-1]), "cost": COST, "seg": {k: study(seg[k], *RULE[k], CORE[k]) for k in SEG}}
    with open(os.path.join(HERE, "index350.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    # 사이트가 이어서 계산하는 데 필요한 현재 명단과, 사이트 시세가 시작되기 전(2026-03-06 이전)의 가격(그날=1)
    codes, start = p["codes"], list(p["days"]).index("2026-03-06")
    members = {k: [str(codes[j]) for j in np.nonzero(mem[-1] == m + 1)[0]] for k, (m, _, _) in SEG.items()}
    a = start - 90
    near = np.nonzero((p["Marcap"][-1] >= 5e10) & np.isfinite(p["full"][start]))[0]
    seed = {"days": [str(d) for d in p["days"][a:start]], "close": {
        str(codes[j]): [None if not np.isfinite(v) else round(float(v), 4) for v in p["Close"][a:start, j] / p["full"][start, j]] for j in near}}
    with open(os.path.join(HERE, "seed.json"), "w", encoding="utf-8") as f:
        json.dump({"from": "2026-12-14", "members": members, "seed": seed}, f, separators=(",", ":"))
    return p, mem, seg, out


if __name__ == "__main__":
    main(sys.argv[1])
