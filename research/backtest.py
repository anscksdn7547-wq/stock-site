#!/usr/bin/env python3
"""후보 찾기 규칙의 과거 성적 (2014~2026). 결과를 research/history.json 에 저장합니다.

준비: pip install pandas pyarrow
자료: github.com/FinanceData/marcap (상장폐지 종목 포함 전 종목 일별 시세), 지수는 fdr_krx_data_cache
실행: python3 research/backtest.py <자료를 둘 폴더>

규칙을 정한 순서
- 2013~2020년 자료로 조건을 찾고, 2021~2022년으로 하나를 골라 확정한 뒤, 2023년 이후는 마지막에 한 번만 채점했다.
- 2023년 이후 성적이 나빠졌지만 그 결과를 보고 '조용한 돌파'의 조건을 다시 고치지 않았다.
- '강세'와 '반등'은 두 기간 모두 손해여서 후보 찾기에서 뺐다.
사는 가격은 신호 다음 거래일 시가, 비용은 왕복 0.4%. 하루에 손절과 상승이 함께 있으면 손절로 본다.
"""
import json
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
YEARS = range(2013, 2027)
COST, STOP, TRAIL, HOLD, COOL = .004, .10, .15, 120, 20
np.seterr(all="ignore")


def fetch(folder):
    raw = "https://raw.githubusercontent.com/FinanceData/"
    os.makedirs(folder, exist_ok=True)
    for y in YEARS:
        for name, url in ((f"m{y}.parquet", f"marcap/master/data/marcap-{y}.parquet"),
                          *((f"{s}-{y}.csv", f"fdr_krx_data_cache/master/data/index/year_{s}/{y}.csv") for s in ("ks11", "kq11"))):
            path = os.path.join(folder, name)
            if not os.path.exists(path):
                urllib.request.urlretrieve(raw + url, path + ".tmp")
                os.replace(path + ".tmp", path)


def panel(folder):
    cols = ["Date", "Code", "Name", "Dept", "Close", "Changes", "Open", "High", "Low", "Volume", "Amount", "Marcap", "MarketId"]
    parts = []
    for y in YEARS:
        d = pd.read_parquet(f"{folder}/m{y}.parquet", columns=cols)
        d["Code"] = d.Code.str.zfill(6)  # 2000년 5월 이전 자료는 앞의 0이 빠져 있다
        parts.append(d[d.MarketId.isin(["STK", "KSQ"]) & (d.Code.str[-1] == "0") & (d.Close > 0)])  # 우선주 제외
    d = pd.concat(parts)
    d["Date"] = pd.to_datetime(d.Date).dt.strftime("%Y-%m-%d")
    d = d.drop_duplicates(["Date", "Code"])
    ix = [pd.concat(pd.read_csv(f"{folder}/{s}-{y}.csv", encoding="utf-8-sig") for y in YEARS)
          .assign(Date=lambda x: x.Date.str[:10]).drop_duplicates("Date").set_index("Date").Close for s in ("ks11", "kq11")]
    days = [x for x in sorted(d.Date.unique()) if x in ix[0].index and x in ix[1].index]
    codes = sorted(d.Code.unique())
    r, c = d.Date.map({x: i for i, x in enumerate(days)}).values, d.Code.map({x: i for i, x in enumerate(codes)}).values

    def grid(v, fill=np.nan):
        a = np.full((len(days), len(codes)), fill)
        a[r, c] = v
        return a
    p = {k: grid(d[k].astype(float).values) for k in cols[4:12]}
    dept = d.Dept.astype(str)
    p["bad"] = grid((dept.str.contains("관리종목|투자주의환기|SPAC") | d.Name.astype(str).str.contains("스팩")).values.astype(float), 0) > 0
    kq = grid((d.MarketId == "KSQ").values.astype(float))
    p["index"] = np.where(kq > 0, ix[1].reindex(days).values[:, None], ix[0].reindex(days).values[:, None])
    # 액면분할 등을 반영한 가격: 하루 수익률(종가/기준가)을 이어 붙인다
    ret = p["Close"] / (p["Close"] - p["Changes"]) - 1
    adj, last = np.full_like(ret, np.nan), np.full(len(codes), np.nan)
    for t in range(len(days)):
        ok = p["Close"][t] > 0
        v = np.where(last > 0, last * (1 + np.where(np.isfinite(ret[t]), ret[t], 0)), p["Close"][t])
        adj[t] = np.where(ok, v, np.nan)
        last = np.where(ok, v, last)
    k = adj / p["Close"]
    for n in ("Open", "High", "Low"):
        p[n] = np.where(p[n] > 0, p[n] * k, np.nan)
    p["Close"], p["days"], p["codes"] = adj, np.array(days), np.array(codes)
    p["full"] = pd.DataFrame(adj).ffill().values
    return p


def shift(a, n):
    r = np.full(a.shape, np.nan)
    if n > 0:
        r[n:] = a[:-n]
    else:
        r[:n] = a[-n:]
    return r


def roll(a, n, f, least=.8):
    return getattr(pd.DataFrame(a).rolling(n, min_periods=int(n * least)), f)().values


def signals(p):
    F, C, I, A = p["full"], p["Close"], p["index"], p["Amount"]
    amt = pd.DataFrame(np.nan_to_num(A)).rolling(20).mean().values
    elig = ((p["Marcap"] >= 1e11) & (amt >= 1e9) & (A >= 5e8) & ~p["bad"] & (p["Volume"] > 0)
            & (np.cumsum(np.isfinite(C), 0) >= 120) & (C > 0))
    day = C / shift(F, 1) - 1
    x = day - (I / shift(I, 1) - 1)
    rank = lambda a: pd.DataFrame(np.where(elig & np.isfinite(a), a, np.nan)).rank(axis=1, pct=True).values
    vol, turn = rank(roll(day, 60, "std")), rank(amt / p["Marcap"])
    ex = lambda n: rank(F / shift(F, n) - I / shift(I, n))
    win = rank(roll(np.where(np.isfinite(x), x > 0, np.nan), 60, "mean"))
    up = I > pd.DataFrame(I).rolling(60).mean().values
    buy = elig & (shift(p["Open"], -1) > 0) & (shift(p["High"], -1) > shift(p["Low"], -1))

    def top(score, k=20):
        s = np.where(buy & np.isfinite(score), score, -np.inf)
        m = np.zeros(s.shape, bool)
        np.put_along_axis(m, np.argpartition(-s, k, axis=1)[:, :k], True, 1)
        return m & np.isfinite(s)
    sig = {
        "breakout": buy & (F / roll(F, 200, "max") >= .9999) & (A / amt > 1.5) & (vol < .35) & (turn < .35) & (day < .15) & up,
        "calm": top(-rank(roll(x, 60, "std"))),
        "steady": top(win + ex(60) * 1e-3),
        "strong": top(ex(60)), "rebound": top(-ex(5)),
        "risk": buy & ((vol >= .9) | (turn >= .9) | (day >= .15)),
    }
    return sig, buy


def cool(m):
    """같은 종목은 COOL일 안에 다시 세지 않는다."""
    t, c = np.nonzero(m)
    o = np.lexsort((t, c))
    keep, lt, lc = np.ones(len(t), bool), -999, -1
    for i in o:
        if c[i] == lc and t[i] - lt < COOL:
            keep[i] = False
        else:
            lt, lc = t[i], c[i]
    return t[keep], c[keep]


def trade(p, t, c, stop=STOP, trail=TRAIL, hold=HOLD):
    """(비용을 뺀 수익률, 같은 기간 지수 수익률, 보유일)"""
    O, L, C, F, I = (p[k] for k in ("Open", "Low", "Close", "full", "index"))
    T, n = len(C), len(t)
    e = shift(O, -1)[t, c]
    out, end, live, peak, sell = np.full(n, np.nan), np.full(n, -1), np.ones(n, bool), e.copy(), np.zeros(n, bool)

    def close(s, px, q):
        out[s], end[s], live[s] = (px / e - 1)[s], q[s], False
    for h in range(1, hold + 1):
        q = t + h
        i = np.minimum(q, T - 1)
        o, x = O[i, c], C[i, c]
        on = live & (q < T) & np.isfinite(o) & np.isfinite(x)
        close(on & sell, o, q)
        on &= live
        if stop:
            close(on & (L[i, c] <= e * (1 - stop)), e * (1 - stop) if h == 1 else np.fmin(o, e * (1 - stop)), q)
            on &= live
        if trail:
            peak = np.where(on, np.fmax(peak, x), peak)
            sell |= on & (x < peak * (1 - trail))
    q = np.minimum(t + hold, T - 1)
    close(live & (t + hold < T), F[q, c], q)
    return out - COST, np.where(end >= 0, I[np.maximum(end, 0), c] / I[t, c] - 1, np.nan), end - t


def main(folder):
    fetch(folder)
    p = panel(folder)
    days, (sig, buy) = p["days"], signals(p)
    year = np.array([int(x[:4]) for x in days])
    bt, bc = np.nonzero(buy)
    pick = np.random.default_rng(1).random(len(bt)) < .12  # 비교 기준: 그날 대상 종목 전체의 무작위 표본
    out = {"to": days[-1], "cost": COST, "stop": STOP, "trail": TRAIL, "hold": HOLD, "methods": {}}
    for mode, kw in (("", {}), ("20", dict(stop=None, trail=None, hold=20))):
        base = pd.Series(trade(p, bt[pick], bc[pick], **kw)[0]).groupby(bt[pick]).mean().reindex(range(len(days))).values
        for k in ("risk",) if mode else ("all", "breakout", "calm", "steady", "strong", "rebound"):
            t, c = (bt[pick], bc[pick]) if k == "all" else cool(sig[k])
            r, ix, d = trade(p, t, c, **kw)
            ok = np.isfinite(r) & (year[t] >= 2014)
            t, r, ix, d = t[ok], r[ok], ix[ok], d[ok]

            def stat(s):
                a, w, l = r[s], r[s & (r > 0)], r[s & (r <= 0)]
                return {"n": int(s.sum()), "win": round(100 * len(w) / len(a)), "pay": round(w.mean() / -l.mean(), 2),
                        "pf": round(w.sum() / -l.sum(), 2), "avg": round(100 * a.mean(), 2), "ex": round(100 * (a - ix[s]).mean(), 2),
                        "base": round(100 * np.nanmean(a - base[t[s]]), 2), "days": round(float(d[s].mean()))}
            y = year[t]
            out["methods"][k] = {"old": stat(y < 2023), "new": stat(y >= 2023), "years": {
                str(v): [int((y == v).sum()), *(round(100 * float(np.nanmean(a[y == v])), 1) for a in (r, r - ix, r - base[t]))]
                for v in range(2014, YEARS.stop) if (y == v).any()}}
            print(k, out["methods"][k]["old"], out["methods"][k]["new"], sep="\n  ")
    with open(os.path.join(HERE, "history.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    return p, sig


if __name__ == "__main__":
    main(sys.argv[1])
