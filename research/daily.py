#!/usr/bin/env python3
"""매일 갱신하는 후보 공식 만들기와 검증 (코스피200·코스닥150). 결과: daily.json, model.json, seed.json.gz, start.json

준비: pip install numpy pandas pyarrow numba lightgbm
실행: python3 research/daily.py <자료 폴더> <작업 폴더> [--open]   (코어 4개로 약 25분. --open 은 마지막 채점까지. 끝낸 단계는 건너뛴다)
자료 폴더: 1995~2026년 marcap-YYYY.parquet → mYYYY.parquet (FinanceData/marcap, 상장폐지 종목 포함),
          year_ks11·year_kq11·year_ks200/YYYY.csv → ks11-YYYY.csv 등 (FinanceData/fdr_krx_data_cache)
          members.json {"d": 날짜, "k200": [코드], "q150": [코드]} 실제 편입 명단. 사이트 기록을 처음부터 새로 시작할 때만 필요하다

공식
1. 신호: 종목마다 시세만으로 57가지 신호를 만들고, 그날 같은 지수의 편입 종목 안에서의 순위(0~250)로 바꾼다.
2. 배운 점수: "이런 순위였던 종목이 다음 10·20·40·60거래일에 편입 종목 평균보다 얼마나 더 올랐나"를
   결정 나무 묶음(LightGBM) 24개가 배운다. 24개 점수를 표준화해 똑같은 비중으로 더한다.
3. 추세 점수: 1년 추세를 재는 네 가지 방법의 평균 순위. 배운 점수에 절반 비중으로 더한다.
4. 띠 규칙: 총점 10위 안에 들면 다음 거래일 시가에 넣고, 30위 밖으로 밀리면 다음 거래일 시가에 뺀다. 같은 비중.
   코스피200은 시가총액 1·2위를 지수 비중만큼(한 종목 최대 10%) 늘 담고 순위에서는 뺀다.

검증
- walk: 해마다 그 전 자료로만 배운 공식으로 다음 한 해를 고른 성적 (2005~2026). 화면의 성적은 모두 이것이다.
- unseen: 공식을 확정한 뒤 딱 한 번 채점한 자료. (가) 1996~1999년 (나) 편입 종목 바로 다음 순위의 종목들.
- 편입 명단: 과거 명단이 공개 자료에 없어 선정 방식대로 재현한다. 4월 말·10월 말까지 6개월 평균 시가총액 순,
  거래대금 하위 15% 제외, 기존 종목은 정원의 110%까지 유지, 6월·12월 중순에 교체. 그 시점까지의 자료만 쓴다.
"""
import gzip
import json
import os
import sys
from multiprocessing import Pool

import numba as nb
import numpy as np
import pandas as pd

import backtest as b

HERE = os.path.dirname(os.path.abspath(__file__))
SEG = {"k200": (0, 200, "ks200"), "q150": (1, 150, "kq11")}  # 시장, 편입 수, 비교 지수
# 보유 기간 4가지 x 복잡도 2가지를 서로 다른 표본으로 세 번. 한 번만 배우면 우연에 따라 연 2~3%p씩 달라져서 평균을 낸다
MODELS = [dict(h=h, leaves=lv, trees=n) for _ in range(3) for h in (10, 20, 40, 60) for lv, n in ((4, 300), (16, 200))]
TREND, TREND_W = ("m250_20", "mad2", "irm250_20", "clen250"), .5
IN, OUT, COST, EVEN = 10, 30, .004, 20  # 들어오는 순위, 나가는 순위, 왕복 비용, 비중을 다시 맞추는 간격(거래일)
CORE, CAP = {"k200": 2, "q150": 0}, .10  # 지수 비중만큼 늘 담는 시가총액 상위 종목 수, 그 한 종목의 최대 비중
FIRST, LAST = 2005, 2026
SPANS = ((2005, 2008), (2009, 2013), (2014, 2017), (2018, 2022), (2023, 2026))
NAMES = ("amt20 beta250 cap cap250 clen120 clen250 clv20 clv60 dturn dturn5 dvol120 gap_ex hi120 hi250 hi60 illq in120 in20 in250 in60 "
         "irm120_0 irm120_20 irm250_20 iss120 iss250 ivol250 ivol60 m120_0 m120_20 m20_0 m250_0 m250_20 m5_0 m60_0 mad mad2 max20 max60 "
         "on120 on20 on250 on60 pvc60 rng20 skew120 turn20 turn250 turn60 updn20 updn60 vol120 vol20 vol250 vol60 win120 win250 win60").split()
RAW = ("full", "Close", "Open", "High", "Low", "Volume", "Amount", "Marcap", "rx")
np.seterr(all="ignore")


# ── 자료 ──────────────────────────────────────────────────────────────
def load(folder, years):
    """시장별 시가총액 320위 안에 든 적이 있는 종목만 읽는다 (메모리 절약)"""
    names, read = set(), pd.read_parquet
    for y in years:
        d = read(f"{folder}/m{y}.parquet", columns=["Date", "Code", "Marcap", "MarketId"])
        d["Code"] = d.Code.str.zfill(6)
        d = d[d.MarketId.isin(["STK", "KSQ"]) & (d.Code.str[-1] == "0") & d.Date.isin(sorted(d.Date.unique())[::10])]
        names |= set(d.Code[d.groupby(["Date", "MarketId"]).Marcap.rank(ascending=False) <= 320])

    def some(path, columns=None):
        d = read(path, columns=columns)
        # 자료 오류: 1998-01-05 코스닥에서 거래가 없던 종목의 전일대비가 잘못 적혀 있다 (시가총액은 그대로다)
        d.loc[(d.Date.astype(str).str[:10] == "1998-01-05") & (d.MarketId == "KSQ") & (d.Volume == 0), "Changes"] = 0
        return d[d.Code.str.zfill(6).isin(names)]
    pd.read_parquet, b.YEARS = some, years
    try:
        return b.panel(folder)
    finally:
        pd.read_parquet = read


def index(folder, days, name, col, years):
    x = pd.concat(pd.read_csv(f"{folder}/{name}-{y}.csv", encoding="utf-8-sig") for y in years)
    x = x.assign(Date=x.Date.str[:10]).drop_duplicates("Date").set_index("Date").reindex(days)
    return pd.Series(np.where(x[col] > 0, x[col], x.Close).astype(float)).ffill().values


def membership(p, kosdaq, years):
    """날짜 x 종목: 1 코스피200, 2 코스닥150, 3 코스피 다음 순위(320위까지), 4 코스닥 다음 순위(320위까지), 0 그 밖"""
    days, has = list(p["days"]), p["Close"] > 0
    cap, amt, cnt = (np.cumsum(np.nan_to_num(x).astype(float), 0) for x in (p["Marcap"], p["Amount"], has))
    out, cur = np.zeros(has.shape, np.int8), {0: set(), 1: set()}
    at = lambda s: int(np.searchsorted(days, s))
    ev = [(at(f"{y}-{a}"), at(f"{y}-{z}")) for y in years for a, z in (("05-01", "06-13"), ("11-01", "12-13"))]
    ev = [e for e in ev if e[0] >= 120 and e[1] < len(days)]
    for i, (z, s) in enumerate(ev):
        a, end = max(0, z - 123), ev[i + 1][1] if i + 1 < len(ev) else len(days)
        for m, size, _ in SEG.values():
            k = np.nonzero(has[z - 1] & (kosdaq[z - 1] == bool(m)) & ~p["bad"][z - 1] & (cnt[z - 1] - cnt[a] >= (z - a) * .9))[0]
            liquid = set(k[np.argsort(-(amt[z - 1] - amt[a])[k])[:int(len(k) * .85)]])
            o = [c for c in k[np.argsort(-(cap[z - 1] - cap[a])[k])] if c in liquid]
            top = o[:int(size * .9)]
            stay = [c for c in o[int(size * .9):int(size * 1.1)] if c in cur[m]]
            cur[m] = set((top + stay + [c for c in o[int(size * .9):] if c not in stay])[:size])
            out[s:end, [c for c in o[:320] if c not in cur[m]]] = m + 3
            out[s:end, list(cur[m])] = m + 1
    return out


def prepare(folder, work, years):
    os.makedirs(work, exist_ok=True)
    p = load(folder, years)
    days = list(p["days"])
    ix = {k + c[0]: index(folder, days, k, c, years) for k in ("ks11", "ks200", "kq11") for c in ("Close", "Open")}
    # 그날 속한 시장의 지수 등락률. 상장 전은 상장한 시장으로 채운다
    kq = pd.DataFrame(np.where(np.isfinite(p["Close"]), np.isclose(p["index"], ix["kq11C"][:, None]), np.nan)).ffill().bfill().values > 0
    p["rx"] = np.where(kq, *(np.r_[np.nan, ix[k][1:] / ix[k][:-1] - 1][:, None] for k in ("kq11C", "ks11C")))
    mem = membership(p, kq, years)
    ok = (mem > 0) & (p["Close"] > 0) & (p["Volume"] > 0) & ~p["bad"] & (np.cumsum(np.isfinite(p["Close"]), 0) >= 120)
    for k in RAW:
        np.save(f"{work}/{k}.npy", p[k].astype("f8"))
    np.save(f"{work}/mem.npy", mem)
    np.save(f"{work}/ok.npy", ok)
    np.savez(f"{work}/meta.npz", days=np.array(days), codes=p["codes"], **ix)


# ── 신호 ──────────────────────────────────────────────────────────────
def lag(a, k):
    out = np.full_like(a, np.nan)
    out[k:] = a[:-k] if k else a
    return out


def total(a, w):
    """창 w의 합과 개수. 값이 80% 이상 있어야 한다"""
    ok = np.isfinite(a)
    s, c = np.cumsum(np.where(ok, a, 0), 0), np.cumsum(ok, 0, dtype="i4")
    s[w:] -= s[:-w].copy()
    c[w:] -= c[:-w].copy()
    return np.where(c >= w * .8, s, np.nan), c


def mean(a, w):
    s, c = total(a, w)
    return s / c


def std(a, w):
    m = mean(a, w)
    return np.sqrt(np.maximum(mean(a * a, w) - m * m, 0))


def high(a, w):
    return pd.DataFrame(a).rolling(w, min_periods=int(w * .8)).max().values


def signals(g):
    """{신호: 날짜 x 종목}. 모두 그날 종가까지의 자료만 쓴다. picks.py의 signals()와 같은 계산이다"""
    F, C, O, H, L, V, A, M, rx = (g(k) for k in RAW)
    has, f = np.isfinite(C), {}
    nan = lambda a: np.where(has, a, np.nan)
    r = nan(F / lag(F, 1) - 1)
    x = r - rx
    # 추세: a일 전부터 z일 전까지의 상승률, 최고가까지의 거리, 이동평균 비율, 추세선의 기울기 x 설명력
    for a, z in ((250, 20), (120, 20), (250, 0), (120, 0), (60, 0), (20, 0), (5, 0)):
        f[f"m{a}_{z}"] = lag(F, z) / lag(F, a) - 1
    for w in (250, 120, 60):
        f[f"hi{w}"] = F / high(F, w)
    f["mad"], f["mad2"] = mean(F, 20) / mean(F, 200) - 1, mean(F, 60) / mean(F, 250) - 1
    y = np.log(F)
    t = np.where(np.isfinite(y), np.arange(len(F), dtype=float)[:, None], np.nan)
    for w in (120, 250):
        mt, my = mean(t, w), mean(y, w)
        ty, tt, yy = mean(t * y, w) - mt * my, mean(t * t, w) - mt * mt, mean(y * y, w) - my * my
        f[f"clen{w}"] = ty / tt * 250 * ty * ty / (tt * yy)
    # 지수를 이긴 날의 비율, 지수 대비 하루 초과수익의 평균/표준편차
    for w in (60, 120, 250):
        f[f"win{w}"] = mean(np.where(np.isfinite(x), x > 0, np.nan), w)
    for a, z in ((250, 20), (120, 0), (120, 20)):
        f[f"irm{a}_{z}"] = mean(lag(x, z), a - z) / std(lag(x, z), a - z)
    # 변동: 표준편차, 지수를 뺀 표준편차, 하루 최대 상승, 내린 날의 변동, 치우침, 베타, 하루 가격 폭
    for w in (20, 60, 120, 250):
        f[f"vol{w}"] = std(r, w)
    f["ivol60"], f["ivol250"] = std(x, 60), std(x, 250)
    f["max20"], f["max60"] = high(np.nan_to_num(r), 20), high(np.nan_to_num(r), 60)
    f["dvol120"] = np.sqrt(mean(np.where(np.isfinite(r), np.minimum(r, 0) ** 2, np.nan), 120))
    m = mean(r, 120)
    f["skew120"] = (mean(r ** 3, 120) - 3 * m * mean(r * r, 120) + 2 * m ** 3) / std(r, 120) ** 3
    mi = mean(rx, 250)
    f["beta250"] = (mean(r * rx, 250) - mean(r, 250) * mi) / (mean(rx * rx, 250) - mi * mi)
    f["rng20"] = mean(nan((H - L) / F), 20)
    # 거래: 거래대금/시가총액, 평소 대비 거래, 오른 날에 몰린 거래, 주가와 거래의 상관, 같은 거래대금에 흔들리는 정도
    A = nan(np.nan_to_num(A))
    a20, a60, a250 = mean(A, 20), mean(A, 60), mean(A, 250)
    f["amt20"], f["turn20"], f["turn60"], f["turn250"] = a20, a20 / M, a60 / M, a250 / M
    f["dturn"], f["dturn5"] = a20 / a250, mean(A, 5) / a60
    f["illq"] = mean(np.abs(r) / np.maximum(A, 1e6), 60)
    up = nan(np.where(r > 0, A, 0))
    for w in (20, 60):
        f[f"updn{w}"] = total(up, w)[0] / total(A, w)[0]
    la = np.log(np.maximum(A, 1e6) / a60)
    f["pvc60"] = (mean(la * r, 60) - mean(la, 60) * mean(r, 60)) / (std(la, 60) * std(r, 60))
    # 규모와 주식 수 변화 (시가총액은 늘었는데 주가는 그대로면 주식을 찍어 낸 것)
    f["cap"], f["cap250"] = M, lag(M, 250)
    for w in (120, 250):
        f[f"iss{w}"] = np.round(np.log(M / lag(M, w)) - np.log(F / lag(F, w)), 4)
    # 밤사이(전날 종가→시가)와 장중(시가→종가) 상승, 하루 가격 폭 안에서 마감 위치
    O = np.where(np.isfinite(O) & has, O, F)
    on, it = nan(np.log(O / lag(F, 1))), nan(np.log(F / O))
    odd = (np.abs(on) > .4) | (np.abs(it) > .6)  # 자료 오류로 보이는 값
    on[odd] = it[odd] = np.nan
    for w in (20, 60, 120, 250):
        f[f"on{w}"], f[f"in{w}"] = mean(on, w), mean(it, w)
    clv = nan(np.where(H - L > 0, ((F - L) - (H - F)) / (H - L), 0))
    f["clv20"], f["clv60"] = mean(clv, 20), mean(clv, 60)
    f["gap_ex"] = std(on, 60) / std(it, 60)
    return f


def part(a):
    """종목을 넷으로 나눠 신호를 계산하고 편입 종목의 값만 남긴다"""
    work, i, n = a
    ok = np.load(f"{work}/ok.npy")
    cols = np.array_split(np.nonzero(ok.any(0))[0], n)[i]
    with np.errstate(all="ignore"):
        f = signals(lambda k: np.load(f"{work}/{k}.npy", mmap_mode="r")[:, cols].astype("f8"))
    np.save(f"{work}/sig{i}.npy", np.stack([f[k][ok[:, cols]] for k in NAMES]).astype("f4"))


@nb.njit(cache=True)
def place(v, cut):
    """하루치씩 0~1 순위. 같은 값은 평균 순위, 값이 없으면 .5"""
    out = np.full(len(v), .5)
    for a, z in zip(cut[:-1], cut[1:]):
        k = a + np.nonzero(np.isfinite(v[a:z]))[0]
        n = len(k)
        if n < 30:
            continue
        o = k[np.argsort(v[k], kind="mergesort")]
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[o[j + 1]] == v[o[i]]:
                j += 1
            out[o[i:j + 1]] = (i + j) / 2 / (n - 1)
            i = j + 1
    return out


def ranks(a):
    """한 묶음(편입 명단 번호 g)의 신호를 순위 0~250으로. 행은 (날짜, 종목) 순서"""
    work, g, n = a
    ok, mem = np.load(f"{work}/ok.npy"), np.load(f"{work}/mem.npy")
    cols = np.array_split(np.nonzero(ok.any(0))[0], n)
    t, j = np.nonzero(ok & (mem == g))
    if not len(t):
        return
    cut = np.r_[np.nonzero(np.diff(np.r_[-1, t]))[0], len(t)]
    X = np.empty((len(t), len(NAMES)), np.uint8)
    sig = [np.load(f"{work}/sig{i}.npy", mmap_mode="r") for i in range(n)]
    full = np.full(ok.shape, np.nan, np.float32)
    for q in range(len(NAMES)):
        for c, s in zip(cols, sig):
            block = np.full((len(ok), len(c)), np.nan, np.float32)
            block[ok[:, c]] = s[q]
            full[:, c] = block
        X[:, q] = np.rint(250 * place(full[t, j].astype("f8"), cut))
    np.save(f"{work}/X{g}.npy", X)
    np.save(f"{work}/tj{g}.npy", np.stack([t, j]).astype("i4"))


# ── 배우기 ────────────────────────────────────────────────────────────
def target(work, g, h):
    """h거래일 동안 같은 날 편입 종목 평균보다 더 오른 정도. 다음 날 시가에 산 경우와 종가에 산 경우의 평균"""
    F, O = (np.load(f"{work}/{k}.npy") for k in ("full", "Open"))
    t, j = np.load(f"{work}/tj{g}.npy")
    P, y = np.where(np.isfinite(O), O, F), 0
    for q in (P, F):
        a = np.full(q.shape, np.nan)
        a[:-1 - h] = q[1 + h:] / q[1:-h] - 1
        v = pd.Series(a[t, j])
        y = y + (v - v.groupby(t).transform("mean")).values / 2
    return np.clip(y, *np.array([-.4, .4]) * (h / 20) ** .5)


def learn(a):
    """모형 i를 해마다 새로 배운다. y년 모형은 y년 1월 1일 전에 결과까지 나온 자료만 쓴다"""
    import lightgbm as lgb
    work, i = a
    c, X, y, t = MODELS[i], [], [], []
    days = np.load(f"{work}/meta.npz")["days"]
    year = np.array([int(d[:4]) for d in days])
    for g in (1, 2):
        v, d = target(work, g, c["h"]), np.load(f"{work}/tj{g}.npy")[0]
        s = (d % 5 == i % 5) & np.isfinite(v) & (year[d] >= 2000)  # 닷새에 하루씩, 모형마다 다른 날
        X.append(np.load(f"{work}/X{g}.npy", mmap_mode="r")[s])
        y.append(v[s])
        t.append(d[s])
    X, y, t = np.concatenate(X), np.concatenate(y), np.concatenate(t)
    for v in range(FIRST, LAST + 2):
        path = f"{work}/tree{i}-{v}.txt"
        if os.path.exists(path):
            continue
        s = t < np.searchsorted(days, f"{v}-01-01") - c["h"] - 2
        m = lgb.train(dict(objective="regression", learning_rate=.04, num_leaves=c["leaves"], min_data_in_leaf=1500, feature_fraction=.3,
                           bagging_fraction=.5, bagging_freq=1, lambda_l2=50, max_bin=63, verbose=-1, num_threads=1, seed=i),
                      lgb.Dataset(X[s], y[s]), c["trees"])
        m.save_model(path + ".tmp")
        os.replace(path + ".tmp", path)


def predict(a):
    """모형 i의 점수. only가 있으면 모든 날을 그 해 모형으로, 없으면 해마다 그 해 모형으로 (age: 모형을 몇 해 묵혀 쓰는지)"""
    import lightgbm as lgb
    work, src, g, i, only, age = (*a, 0)[:6]
    path = f"{src}/P{g}-{i}.npy" if not age else f"{src}/old{age}-{g}-{i}.npy"
    if not os.path.exists(f"{src}/X{g}.npy") or os.path.exists(path):
        return
    X, t = np.load(f"{src}/X{g}.npy", mmap_mode="r"), np.load(f"{src}/tj{g}.npy")[0]
    days = np.load(f"{src}/meta.npz")["days"]
    out = np.full(len(t), np.nan)
    for v in [only] if only else range(FIRST + age, LAST + 1):
        a, z = (0, len(t)) if only else np.searchsorted(t, np.searchsorted(days, [f"{v}-01-01", f"{v + 1}-01-01"]))
        if z > a:
            out[a:z] = lgb.Booster(model_file=f"{work}/tree{i}-{v - age}.txt").predict(np.asarray(X[a:z]), num_threads=1)
    np.save(path, out)


# ── 점수와 매매 ───────────────────────────────────────────────────────
def z(v, t):
    """그날 편입 종목 안에서 평균 0, 표준편차 1로"""
    s = pd.Series(v).groupby(t)
    return ((v - s.transform("mean")) / s.transform(lambda x: x.std(ddof=0))).values


@nb.njit(cache=True)
def trade(S, O, F, buy, sell, nin, nout, cost, t0, even):
    """띠 규칙. t일 점수로 t+1일 시가에 바꾼다. 돌려주는 것: 시가→시가 수익률, 교체율, 거래 [(종목, 산 날, 판 날)], 종목 수, 바뀐 종목 수"""
    T, N = S.shape
    v, cash, ent, rk = np.zeros(N), 1., np.full(N, -1, np.int64), np.empty(N, np.int64)
    ret, to, num, chg = np.full(T, np.nan), np.zeros(T), np.zeros(T, np.int64), np.zeros(T, np.int64)
    log = [(0, 0, 0)]
    log.pop()
    for t in range(t0, T - 1):
        e, V0 = t + 1, cash + v.sum()
        o = np.argsort(np.where(np.isfinite(S[t]), -S[t], np.inf), kind="mergesort")
        m = np.isfinite(S[t]).sum()
        rk[:] = N + 1
        for i in range(m):
            rk[o[i]] = i + 1
        if m < 30:
            ret[t] = 0.
            continue
        moved, n = 0., 0
        for j in range(N):  # 밀려난 종목 팔기 (하한가 등으로 못 팔면 다음 날 다시)
            if ent[j] >= 0:
                if rk[j] > nout and sell[e, j]:
                    cash += v[j] * (1 - cost / 2)
                    moved += v[j]
                    v[j] = 0.
                    log.append((j, ent[j], e))
                    ent[j] = -1
                    chg[t] += 1
                else:
                    n += 1
        new = [j for j in o[:min(m, nin)] if ent[j] < 0 and buy[e, j]]
        free = np.array([ent[j] >= 0 and buy[e, j] and sell[e, j] for j in range(N)])  # 오늘 비중을 바꿀 수 있는 종목
        n2, V = n + len(new), cash + v.sum()
        if n2 and (t - t0) % even == 0:  # 모두 같은 비중으로
            k, rest = free.sum() + len(new), cash + v[free].sum()
            if k:
                g = rest / k
                d = np.abs(v[free] - g).sum() + g * len(new)
                for j in new:
                    v[j] = g
                    free[j] = True
                v[free] = g * (1 - d * cost / 2 / rest)
                cash = 0.
                moved += d
        elif n2:
            g, have = V / n2, v[free].sum()
            need = g * len(new)
            if need > cash and have > 0:  # 새 종목 살 돈이 모자라면 가진 종목을 조금씩 판다
                x = min(need - cash, have * .9)
                v[free] *= 1 - x / have
                cash += x * (1 - cost / 2)
                moved += x
            if len(new):
                g = min(cash / len(new), g)
                for j in new:
                    v[j] = g * (1 - cost / 2)
                    cash -= g
                    moved += g
            have = v[free].sum()
            if cash > 1e-9 and have > 0:  # 남으면 가진 종목에 나눠 산다
                v[free] *= 1 + cash / have * (1 - cost / 2)
                moved += cash
                cash = 0.
        for j in new:
            ent[j] = e
        for j in range(N):
            if ent[j] >= 0:
                a, z = O[e, j], O[e + 1, j] if e + 1 < T else F[e, j]
                if a > 0 and z > 0:
                    v[j] *= z / a
        ret[t], to[t], num[t] = (cash + v.sum()) / V0 - 1, moved / 2 / V0, n2
        chg[t] += len(new)
    for j in range(N):
        if ent[j] >= 0:
            log.append((j, ent[j], T))
    return ret, to, log, num, chg


class Group:
    """편입 명단 g의 점수와 가격을 날짜 x 종목으로 묶어 매매를 흉내 낸다"""

    def __init__(self, src, g, bench=None):
        self.src, self.g, self.seg = src, g, {1: "k200", 2: "q150"}.get(g)
        meta, mem = np.load(f"{src}/meta.npz"), np.load(f"{src}/mem.npy", mmap_mode="r")
        self.t, j = np.load(f"{src}/tj{g}.npy")
        self.days, self.use = meta["days"], np.unique(j)
        self.j = np.searchsorted(self.use, j)
        self.codes, self.year = meta["codes"][self.use], np.array([int(d[:4]) for d in self.days])
        q = lambda k: np.load(f"{src}/{k}.npy", mmap_mode="r")[:, self.use].astype("f8")
        self.F, O, H, L, V = (q(k) for k in ("full", "Open", "High", "Low", "Volume"))
        self.O = np.where(np.isfinite(O), O, self.F)
        before, one, live = np.vstack([self.F[:1] * np.nan, self.F[:-1]]), ~(H > L), V > 0
        gone = pd.DataFrame(np.isfinite(q("Close"))).rolling(10, min_periods=1).sum().values == 0  # 열흘 동안 시세가 없으면(상장폐지·합병) 마지막 가격에 정리한다
        self.buy, self.sell = live & ~(one & (self.O > before)), live & ~(one & (self.O < before)) | gone  # 상한가 잠김이면 못 사고 하한가 잠김이면 못 판다
        b = bench or {0: "ks200", 1: "kq11"}[(g - 1) % 2]
        self.ic, self.io, self.kc, self.ko = meta[b + "C"], meta[b + "O"], meta["ks11C"], meta["ks11O"]
        self.M = np.where(mem[:, self.use] == g, np.nan_to_num(q("Marcap")), 0)
        self.X = np.load(f"{src}/X{g}.npy", mmap_mode="r")

    def score(self, w=TREND_W, models=range(len(MODELS)), raw=None):
        """날짜 x 종목 총점. raw: 모형별 점수 (없으면 predict()가 남긴 해마다의 점수)"""
        trend = sum(self.X[:, NAMES.index(k)].astype(float) for k in TREND)
        s = z(sum(z(np.load(f"{self.src}/P{self.g}-{i}.npy") if raw is None else raw[i], self.t) for i in models), self.t) if models else 0
        return self.grid(s + w * z(trend, self.t))

    def grid(self, v):
        S = np.full(self.F.shape, np.nan)
        S[self.t, self.j] = v
        return S

    def run(self, S, nin=IN, nout=OUT, cost=COST, first=FIRST, late=0, at="open", core=None, cap=CAP, even=EVEN):
        """하루 수익률(포트폴리오, 지수, 코스피)과 거래 목록. late: 며칠 늦게 따라 사는지"""
        core = CORE.get(self.seg, 0) if core is None else core
        P = self.O if at == "open" else self.F
        t0 = max(int(np.searchsorted(self.days, str(first))) - 2, int(self.t.min()))
        nxt = lambda a, last: np.r_[a[2:] / a[1:-1] - 1, last / a[-1] - 1, np.nan]
        S = np.vstack([S[:1].repeat(late, 0) * np.nan, S[:len(S) - late]]) if late else S.copy()
        big = np.zeros(S.shape)
        if core:
            o, share = np.argsort(-self.M, 1, kind="stable")[:, :core], self.M / self.M.sum(1, keepdims=True)
            np.put_along_axis(big, o, np.minimum(np.take_along_axis(share, o, 1), cap), 1)
            S[big > 0] = np.nan
        r, to, log, num, chg = trade(S, P, self.F, self.buy, self.sell, nin, nout, cost, t0, even)
        w = np.nan_to_num(big.sum(1))
        R = np.zeros(S.shape)
        R[:-2], R[-2] = P[2:] / P[1:-1] - 1, self.F[-1] / P[-1] - 1
        r = (big * np.nan_to_num(R)).sum(1) + (1 - w) * r
        i, k = ((self.io, self.ko) if at == "open" else (self.ic, self.kc))
        return dict(r=r, b=nxt(i, self.ic[-1]), k=nxt(k, self.kc[-1]), to=to * (1 - w), log=log, num=num, chg=chg)

    def stat(self, x, a=FIRST, z=LAST):
        d = np.r_[self.year[1:], self.year[-1]]  # 수익이 나는 날의 해
        month = np.array([m[:7] for m in np.r_[self.days[1:], self.days[-1:]]])
        s = np.isfinite(x["r"]) & np.isfinite(x["b"]) & (d >= a) & (d <= z)
        r, i, k = (np.log1p(x[q][s]) for q in "rbk")
        e = pd.Series(r - i).groupby(month[s]).sum().values
        year = {int(y): [round(100 * float(np.expm1(v[d[s] == y].sum())), 1) for v in (r, i, k)] for y in np.unique(d[s])}
        c, n = np.r_[0, np.cumsum(r)], sum(1 / (self.year == y).sum() for y in d[s])  # n: 햇수 (해마다 거래일 수가 다르다)
        per = lambda v: round(100 * float(np.expm1(v.sum() / n)), 1)
        return {"r": per(r), "b": per(i), "ks": per(k), "t": round(float(e.mean() / e.std() * len(e) ** .5), 1),
                "won": sum(v[0] > v[1] for v in year.values()), "of": len(year), "loss": sum(v[0] < 0 for v in year.values()),
                "month": round(100 * float((e > 0).mean())), "dd": round(100 * float(np.expm1((c - np.maximum.accumulate(c)).min()))),
                "turn": round(float(x["to"][s].sum() / n), 1), "years": year}

    def picks(self, x):
        """추천 한 건마다 다음 날 시가에 사서 빠진 다음 날 시가에 판 결과"""
        T, out = len(self.days), []
        for j, a, z in x["log"]:
            p, i = (self.O[z, j], self.io[z]) if z < T else (self.F[-1, j], self.ic[-1])
            out.append((p / self.O[a, j] - 1 - COST, i / self.io[a] - 1, z - a))
        r, i, d = np.array(out).T
        e, pct = r - i, lambda v: round(100 * float(v), 1)
        return {"n": len(r), "beat": pct((e > 0).mean()), "up": pct((r > 0).mean()), "avg": pct(r.mean()), "idx": pct(i.mean()),
                "win": pct(e[e > 0].mean()), "lose": pct(e[e <= 0].mean()), "days": [int(np.percentile(d, q)) for q in (25, 50, 75)]}


def average(g):
    """그 묶음 전체를 똑같은 비중으로 산 성적 (비용 없음)"""
    return g.run(g.grid(np.ones(len(g.t))), 10 ** 6, 10 ** 6, cost=0, core=0)


def study(a):
    src, g = a
    G = Group(src, g)
    S = G.score()
    base = G.run(S)
    s = np.isfinite(base["r"])
    out = {**G.stat(base), "spans": [[a, z, *(G.stat(base, a, z)[k] for k in ("r", "b", "ks"))] for a, z in SPANS],
           "num": round(float(base["num"][s].mean()), 1), "chg": round(float(base["chg"][s].mean()), 2),
           "busy": round(100 * float((base["chg"][s] > 0).mean())), "picks": G.picks(base)}
    pick = lambda f: [i for i, m in enumerate(MODELS) if f(i, m)]
    tests = {"비용을 1.5배로 (0.6%)": dict(cost=.006), "비용을 두 배로 (0.8%)": dict(cost=.008), "다음 날 시가 대신 종가에 매매": dict(at="close"),
             "하루 늦게 따라 삼": dict(late=1), "사흘 늦게 따라 삼": dict(late=3), "10위 안 → 20위 밖": dict(nout=20), "10위 안 → 40위 밖": dict(nout=40),
             "5위 안 → 20위 밖": dict(nin=5, nout=20), "15위 안 → 30위 밖": dict(nin=15), "20위 안 → 40위 밖": dict(nin=20, nout=40)}
    if G.seg == "k200":
        tests |= {"초대형 종목을 따로 담지 않음": dict(core=0), "초대형 종목 상한 5%": dict(cap=.05), "초대형 종목 상한 없음": dict(cap=1)}
    rows = {k: G.stat(G.run(S, **kw)) for k, kw in tests.items()}
    for k, kw in {"추세 점수 없이 배운 점수만": dict(w=0), "추세 비중 두 배": dict(w=2 * TREND_W), "추세 점수만": dict(models=[], w=1),
                  "짧은 기간(10·20일) 모형만": dict(models=pick(lambda i, m: m["h"] <= 20)), "긴 기간(40·60일) 모형만": dict(models=pick(lambda i, m: m["h"] > 20)),
                  **{f"{a}번째 표본으로만 배움": dict(models=pick(lambda i, m: i // 8 == a - 1)) for a in (1, 2, 3)}}.items():
        rows[k] = G.stat(G.run(G.score(**kw)))
    # 지수가 200일 평균 아래면 절반만 투자
    under = G.ic < pd.Series(G.ic).rolling(200).mean().values
    x = dict(base, r=np.where(under, base["r"] / 2, base["r"]) - np.abs(np.diff(under, prepend=False)) * COST / 4)
    rows["지수가 200일 평균 아래면 절반만 투자"] = G.stat(x)
    rows["편입 종목 전체를 같은 비중으로"] = G.stat(average(G))
    out["tests"] = {k: [v[q] for q in ("r", "b", "won", "of", "dd")] for k, v in rows.items()}
    np.savez(f"{src}/run{g}.npz", r=base["r"], b=base["b"], k=base["k"])
    return out


def aged(a):
    """공식을 새로 배우지 않고 3년을 묵혀 쓰면: [제때 배운 성적, 묵힌 성적, 지수] (2009년부터)"""
    src, g = a
    G = Group(src, g)
    x, y = (G.stat(G.run(G.score(raw=raw), first=2009), 2009) for raw in (None, [np.load(f"{src}/old3-{g}-{i}.npy") for i in range(len(MODELS))]))
    return [x["r"], y["r"], x["b"]]


def unseen(a):
    """공식을 정할 때 쓰지 않은 자료. 비교 대상은 지수와 그 묶음 전체의 평균"""
    src, g, first, last = a
    G = Group(src, g)
    x, m = G.run(G.score(), first=first, core=None if g < 3 else 0), G.run(G.grid(np.ones(len(G.t))), 10 ** 6, 10 ** 6, cost=0, core=0, first=first)
    a = int(str(first)[:4])
    s, y = G.stat(x, a, last), G.stat({**x, "b": m["r"]}, a, last)
    return {**{k: s[k] for k in ("r", "b", "t", "won", "of", "dd", "years")}, "all": y["b"], "all_t": y["t"], "all_won": y["won"], "picks": G.picks(x),
            "from": str(G.days[np.nonzero(np.isfinite(x["r"]))[0][0] + 1]), "to": str(G.days[-1])}


# ── 사이트로 내보내기 ─────────────────────────────────────────────────
THEMES = {  # 화면에 보여줄 주제와 신호 설명
    "1년 추세": {
        "m250_20": "1년 전부터 1개월 전까지의 상승률", "m250_0": "1년 상승률", "m120_20": "6개월 전부터 1개월 전까지의 상승률", "m120_0": "6개월 상승률",
        "mad": "최근 1개월 평균 주가 / 10개월 평균 주가", "mad2": "최근 3개월 평균 주가 / 1년 평균 주가",
        "clen120": "6개월 추세선이 가파르고 고른 정도", "clen250": "1년 추세선이 가파르고 고른 정도",
        "hi250": "1년 최고가에 가까운 정도", "hi120": "6개월 최고가에 가까운 정도",
        "irm250_20": "1년 동안 지수를 꾸준히 이긴 정도 (최근 1개월 제외)", "irm120_20": "6개월 동안 지수를 꾸준히 이긴 정도 (최근 1개월 제외)",
        "irm120_0": "6개월 동안 지수를 꾸준히 이긴 정도", "win250": "1년 중 지수를 이긴 날의 비율", "win120": "6개월 중 지수를 이긴 날의 비율"},
    "최근 석 달": {
        "m5_0": "1주 상승률", "m20_0": "1개월 상승률", "m60_0": "3개월 상승률", "hi60": "3개월 최고가에 가까운 정도", "win60": "3개월 중 지수를 이긴 날의 비율"},
    "안정성": {
        "vol20": "1개월 주가 변동", "vol60": "3개월 주가 변동", "vol120": "6개월 주가 변동", "vol250": "1년 주가 변동",
        "ivol60": "지수 움직임을 뺀 3개월 변동", "ivol250": "지수 움직임을 뺀 1년 변동", "max20": "1개월 중 하루 최대 상승률", "max60": "3개월 중 하루 최대 상승률",
        "dvol120": "6개월 동안 내린 날의 변동", "beta250": "지수가 움직일 때 함께 움직이는 정도", "rng20": "하루 고가와 저가의 차이", "skew120": "급등이 급락보다 많은 정도"},
    "거래": {
        "turn20": "시가총액 대비 1개월 거래대금", "turn60": "시가총액 대비 3개월 거래대금", "turn250": "시가총액 대비 1년 거래대금",
        "dturn": "1년 평균과 비교한 최근 1개월 거래대금", "dturn5": "3개월 평균과 비교한 최근 1주 거래대금", "amt20": "1개월 평균 거래대금",
        "illq": "같은 거래대금에 주가가 흔들리는 정도", "updn20": "1개월 거래 중 오른 날의 몫", "updn60": "3개월 거래 중 오른 날의 몫", "pvc60": "거래가 늘 때 주가가 오른 정도"},
    "밤사이·장중": {
        "on20": "1개월 동안 밤사이(전날 종가→시가) 오른 정도", "on60": "3개월 동안 밤사이 오른 정도", "on120": "6개월 동안 밤사이 오른 정도", "on250": "1년 동안 밤사이 오른 정도",
        "in20": "1개월 동안 장중(시가→종가) 오른 정도", "in60": "3개월 동안 장중 오른 정도", "in120": "6개월 동안 장중 오른 정도", "in250": "1년 동안 장중 오른 정도",
        "clv20": "1개월 동안 그날 고가 가까이에서 마감한 정도", "clv60": "3개월 동안 그날 고가 가까이에서 마감한 정도", "gap_ex": "장중 변동에 비해 밤사이 변동이 큰 정도"},
    "크기·주식 수": {
        "cap": "시가총액", "cap250": "1년 전 시가총액", "iss120": "6개월 동안 늘어난 주식 수", "iss250": "1년 동안 늘어난 주식 수"}}
assert sorted(k for v in THEMES.values() for k in v) == sorted(NAMES)


def export(work, year, name):
    """year년에 쓸 모형(그 전 자료를 모두 배운 것)을 파이썬만으로 계산할 수 있는 숫자로 옮긴다"""
    out = []
    for i in range(len(MODELS)):
        m = {k: [] for k in ("root", "f", "t", "l", "r", "v", "leaf")}
        for block in open(f"{work}/tree{i}-{year}.txt", encoding="utf-8").read().split("\nTree=")[1:]:
            q = {k: v.split() for k, v in (line.split("=", 1) for line in block.split("\n") if "=" in line)}
            n, e = len(m["f"]), len(m["leaf"])
            child = lambda x: int(x) + n if int(x) >= 0 else int(x) - e  # 음수는 잎: ~번호
            m["root"].append(n)
            m["f"] += map(int, q["split_feature"])
            m["t"] += [int(float(x)) for x in q["threshold"]]
            m["l"] += map(child, q["left_child"])
            m["r"] += map(child, q["right_child"])
            m["v"] += [float(f"{float(x):.4g}") for x in q["internal_value"]]
            m["leaf"] += [float(f"{float(x):.5g}") for x in q["leaf_value"]]
        out.append(m)
    with open(os.path.join(HERE, name), "w", encoding="utf-8") as f:
        json.dump({"names": NAMES, "themes": {k: list(v) for k, v in THEMES.items()}, "trend": TREND, "trend_w": TREND_W, "in": IN, "out": OUT, "cost": COST, "even": EVEN,
                   "core": CORE, "cap": CAP, "models": out}, f, ensure_ascii=False, separators=(",", ":"))


def learned(work):
    """공식이 배운 내용: 신호가 낮은 1/5부터 높은 1/5까지, 총점에 평균 몇 점(표준편차 단위)을 보태는가 (최근 5년)"""
    import lightgbm as lgb
    X, t = np.concatenate([np.load(f"{work}/X{g}.npy") for g in (1, 2)]), np.concatenate([np.load(f"{work}/tj{g}.npy")[0] for g in (1, 2)])
    days = np.load(f"{work}/meta.npz")["days"]
    s = np.nonzero(t >= np.searchsorted(days, f"{LAST - 4}-01-01"))[0]
    s = np.random.default_rng(0).choice(s, 12000, replace=False)
    X, c = np.asarray(X[s]), 0
    for i in range(len(MODELS)):
        v = lgb.Booster(model_file=f"{work}/tree{i}-{LAST + 1}.txt").predict(X, pred_contrib=True, num_threads=1)[:, :-1]
        c = c + v / v.sum(1).std()
    c = c / c.sum(1).std()
    T = X[:, [NAMES.index(k) for k in TREND]].astype(float)
    c[:, [NAMES.index(k) for k in TREND]] += TREND_W * (T - T.mean(0)) / T.sum(1).std()
    fifth, size, out = np.minimum(X // 50, 4), {}, []
    for theme, v in THEMES.items():
        size[theme] = round(float(np.abs(c[:, [NAMES.index(k) for k in v]].sum(1)).mean()), 3)
        for k, text in v.items():
            q = NAMES.index(k)
            out.append([theme, text, round(float(np.abs(c[:, q]).mean()), 3), *(round(float(c[fifth[:, q] == i, q].mean()), 2) for i in range(5))])
    return {"themes": size, "signals": sorted(out, key=lambda r: -r[2])}


def seed(folder, work):
    """사이트가 이어서 계산할 수 있도록 최근 290거래일의 원본 시세(편입될 만한 종목만)를 담는다.
    한 줄: 시가, 고가, 저가, 종가, 전일대비, 거래가 있었는지, 거래대금(만 원), 주식 수"""
    days = list(np.load(f"{work}/meta.npz")["days"])[-290:]
    d = pd.concat(pd.read_parquet(f"{folder}/m{y}.parquet") for y in (LAST - 1, LAST))
    d["Date"] = pd.to_datetime(d.Date).dt.strftime("%Y-%m-%d")
    d = d[(d.Code.str[-1] == "0") & d.Date.isin(days) & d.MarketId.isin(["STK", "KSQ"]) & (d.Close > 0)].drop_duplicates(["Date", "Code"])
    cap = d[d.Date >= days[-120]].groupby(["MarketId", "Code"]).Marcap.mean()
    meta, mem = np.load(f"{work}/meta.npz"), np.load(f"{work}/mem.npy", mmap_mode="r")
    was = meta["codes"][((mem[-130:] == 1) | (mem[-130:] == 2)).any(0)]  # 최근 반년 동안 편입된 적이 있는 종목
    keep = sorted({c for m, n in (("STK", 260), ("KSQ", 230)) for c in cap[m].nlargest(n).index} | set(map(str, was)))
    at, rows = {x: i for i, x in enumerate(days)}, {c: [0] * len(days) for c in keep}
    for c, x, *v in d[d.Code.isin(keep)][["Code", "Date", "Open", "High", "Low", "Close", "Changes", "Volume", "Amount", "Stocks"]].fillna(0).itertuples(index=False):
        rows[c][at[x]] = [*map(int, v[:5]), int(v[5] > 0), round(v[6] / 1e4), int(v[7])]
    ix = {k: [round(float(v), 2) for v in index(folder, days, s, "Close", (LAST - 1, LAST))] for k, s in (("kospi", "ks11"), ("kosdaq", "kq11"))}
    text = json.dumps({"days": [str(x) for x in days], **ix, "rows": rows}, separators=(",", ":")).encode()
    with open(os.path.join(HERE, "seed.json.gz"), "wb") as f:
        f.write(gzip.compress(text, 9, mtime=0))


def begin(folder, work, ago=22):
    """사이트 기록의 출발점: 실제 편입 명단(members.json)과, 목록을 거슬러 계산하기 시작하는 ago거래일 전에 담고 있던 종목"""
    import lightgbm as lgb
    meta, hold = np.load(f"{work}/meta.npz"), {}
    days = list(meta["days"])
    d0 = len(days) - ago
    for k, g in (("k200", 1), ("q150", 2)):
        G = Group(work, g)
        s = G.t >= np.searchsorted(meta["days"], f"{LAST}-01-01")
        raw = []
        for i in range(len(MODELS)):
            v = np.full(len(G.t), np.nan)
            v[s] = lgb.Booster(model_file=f"{work}/tree{i}-{LAST + 1}.txt").predict(np.asarray(G.X[s]), num_threads=1)
            raw.append(v)
        x = G.run(G.score(raw=raw), first=LAST)
        hold[k] = sorted(str(G.codes[j]) for j, a, z in x["log"] if a <= d0 < z)
    with open(f"{folder}/members.json", encoding="utf-8") as f:
        real = json.load(f)
    with open(os.path.join(HERE, "start.json"), "w", encoding="utf-8") as f:
        json.dump({"d": str(days[d0]), "live": real["d"], "from": real["d"], "members": {k: sorted(real[k]) for k in SEG}, "hold": hold}, f, ensure_ascii=False, indent=0)


def both(work):
    """두 시장에 반씩 투자한 성적과 두 지수의 평균"""
    a, c = (dict(np.load(f"{work}/run{g}.npz")) for g in (1, 2))
    x = {k: (a[k] + c[k]) / 2 for k in "rbk"}
    s = Group(work, 1).stat({**x, "to": np.zeros(len(x["r"]))})
    return {k: s[k] for k in ("r", "b", "t", "won", "of", "loss", "dd", "month", "years")}


def fill(folder):
    """코스닥 지수는 1996년 7월에 시작한다. 그 전 날짜는 첫 값으로 채운다 (그때는 코스닥 종목이 없어 계산에는 쓰이지 않는다)"""
    if not os.path.exists(f"{folder}/kq11-1995.csv"):
        q = pd.read_csv(f"{folder}/kq11-1996.csv", encoding="utf-8-sig")
        for y in (1995, 1996):
            k = pd.read_csv(f"{folder}/ks11-{y}.csv", encoding="utf-8-sig")
            k = k[~k.Date.str[:10].isin(q.Date.str[:10])].assign(**{c: q.Close.iloc[0] for c in ("Close", "Open", "High", "Low")})
            (pd.concat([k, q]) if y == 1996 else k).sort_values("Date").to_csv(f"{folder}/kq11-{y}.csv", index=False, encoding="utf-8-sig")


def main(folder, work, hidden=True):
    new, old, n = f"{work}/new", f"{work}/old", len(MODELS)
    if not os.path.exists(f"{new}/meta.npz"):
        prepare(folder, new, range(1998, LAST + 1))
    print("자료", flush=True)
    with Pool(4, np.seterr, ("ignore",), maxtasksperchild=1) as pool:
        if not os.path.exists(f"{new}/sig7.npy"):
            pool.map(part, [(new, i, 8) for i in range(8)], 1)
        pool.map(ranks, [(new, g, 8) for g in (1, 2, 3, 4) if not os.path.exists(f"{new}/X{g}.npy")], 1)
        print("신호", flush=True)
        pool.map(learn, [(new, i) for i in range(n)], 1)
        print("배우기", flush=True)
        pool.map(predict, [(new, new, g, i, 0) for g in (1, 2) for i in range(n)], 1)
        out = {"to": str(np.load(f"{new}/meta.npz")["days"][-1]), "cost": COST, "in": IN, "out": OUT, "cap": CAP, "core": CORE}
        out["seg"] = dict(zip(SEG, pool.map(study, [(new, 1), (new, 2)], 1)))
        out["both"], out["learned"] = both(new), learned(new)
        pool.map(predict, [(new, new, g, i, 0, 3) for g in (1, 2) for i in range(n)], 1)
        out["aged"] = dict(zip(SEG, pool.map(aged, [(new, 1), (new, 2)], 1)))
        print("성적", json.dumps({k: [v[q] for q in ("r", "b", "t", "won", "loss", "dd")] for k, v in {**out["seg"], "both": out["both"]}.items()}), flush=True)
        if hidden:  # 공식을 확정한 뒤 한 번만
            if not os.path.exists(f"{old}/X2.npy"):
                fill(folder)
                prepare(folder, old, range(1995, 2000))
                pool.map(part, [(old, i, 2) for i in range(2)], 1)
                pool.map(ranks, [(old, g, 2) for g in (1, 2)], 1)
            pool.map(predict, [(new, old, g, i, LAST + 1) for g in (1, 2) for i in range(n)] + [(new, new, g, i, 0) for g in (3, 4) for i in range(n)], 1)
            keys = ("old_k200", "old_q150", "next_kospi", "next_kosdaq")
            out["unseen"] = dict(zip(keys, pool.map(unseen, [(old, 1, "1996-05", 1999), (old, 2, "1997-08", 1999), (new, 3, FIRST, LAST), (new, 4, FIRST, LAST)], 1)))
            print("열어 보지 않은 자료", json.dumps({k: [v[q] for q in ("r", "b", "all", "t", "all_t", "won", "of")] for k, v in out["unseen"].items()}), flush=True)
        elif os.path.exists(os.path.join(HERE, "daily.json")):  # 한 번 채점한 결과는 그대로 둔다
            with open(os.path.join(HERE, "daily.json"), encoding="utf-8") as f:
                out["unseen"] = json.load(f).get("unseen", {})
    export(new, LAST + 1, "model.json")
    with open(os.path.join(HERE, "daily.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    seed(folder, new)
    if os.path.exists(f"{folder}/members.json"):
        begin(folder, new)


if __name__ == "__main__":
    main(*sys.argv[1:3], *(["--open" in sys.argv]))
