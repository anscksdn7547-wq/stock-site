#!/usr/bin/env python3
"""저점돌파 찾기의 점수 만들기와 검증 (코스피·코스닥의 모든 보통주). 결과: low.json (--seed: low_seed.json.gz)

준비: pip install numpy pandas pyarrow numba lightgbm
실행: python3 research/low_study.py <자료 폴더> <작업 폴더> [--seed]   (폴더는 flow_study.py와 같은 것을 쓴다. 그쪽 단계가 끝나 있으면 코어 4개로 약 3분)

찾는 모습: 크게 떨어진 뒤 횡보하다가, 평균선이 정배열인 채로 5일선이 20일선을 넘은 종목
1. 지난 3년(750거래일) 최고 종가보다 30% 넘게 아래  2. 최근 60거래일 종가의 최고가 최저보다 40%까지만 위
3. 20일선 > 120일선 > 240일선  4. 5일선이 20일선을 아래에서 위로 넘은 지 20거래일 안이고 지금도 위
대상은 세력찾기와 같다(시가총액 300억 원, 20일 평균 거래대금 3억 원 이상, 관리·환기종목과 스팩 제외).

점수: 다섯 주제(THEMES)의 그날 순위 평균을 더한 값과 세력찾기 점수(flow_study.py가 두 해마다 그 전 자료로만 새로 배운 것)를 각각 표준화해 더한다.
  화면의 0~100은 2007~2020년에 이 모습이던 줄 가운데 아래에서 몇 %인지다.

검증
- 모습과 점수, 사고파는 규칙은 2003~2020년으로만 골랐다. 2021년부터의 결과는 모두 적어 둔 뒤에 한 번 열었다.
- 합격 기준은 미리 세 가지로 정했다. (가) 1~5위의 그 뒤 수익률이 비슷한 종목보다 높다 (나) 규칙대로 굴린 한 해 수익률이 코스피보다 높다
  (다) 대상 종목을 무작위로 4분의 3만 남긴 여러 번의 평균이 코스피보다 높다. 셋 다 넘었지만 (나)와 (다)는 한 종목(광전자)의 덕이 커서
  사고파는 목록이 아니라 지켜볼 목록으로 쓴다.
- '비슷한 종목'은 같은 날 떨어진 정도 3칸 x 변동성 3칸 x 시가총액 4칸이 같은 종목들의 평균이다.
- 점수가 80점 이상일 때만 사는 규칙도 시험했지만 2021년부터는 더 나빠서 쓰지 않는다.
"""
import gzip
import json
import os
import sys
import time

import flow_study as F
import numba as nb
import numpy as np
import pandas as pd
from flow_study import HERE, LAST, NEW, OLD, get, put, rows

COST, SLOTS, HOLD, STOP = .006, 5, 20, .15
THEMES = {"지난 1년이 조용했는지": {"turn250": -1, "nbig250": -1, "vol120": -1}, "1년 고점과 평균 단가에 가까운지": {"hi250": 1, "vw120": 1},
          "원래 주가에서 많이 떨어졌는지": {"h750": -1}, "요즘 과열되지 않았는지": {"turn20": -1, "obvd60": -1, "mjb60": -1}, "작은 회사인지": {"lcap": -1}}
SHAPE = "h750 line gap cd cb60".split()  # 3년 최고 종가 대비, 평균선이 늘어선 순서(0이 정배열), 5일선/20일선-1, 넘은 지 며칠, 60일 폭
LATER = "r60 r120 r250 hit250 hit500 half250".split()  # 그 뒤의 등락률, 1년·2년 안에 3년 최고 종가에 닿았는지, 1년 안에 떨어진 폭의 절반을 되찾았는지
BANDS = ((80, 101), (60, 80), (40, 60), (20, 40), (0, 20))
AFTER = (20, 60, 120, 250)


# ── 1. 모습과 그 뒤의 결과 ────────────────────────────────────────────
@nb.njit(cache=True)
def shape(D, O, H, C, at, ndays, nx, ny):
    """거래가 있던 날만 이은 한 종목에서, at번째 거래일마다 [모습 SHAPE], [결과 LATER]"""
    n = len(C)
    X, Y, S, ago = np.full((len(at), nx), np.nan, np.float32), np.full((len(at), ny), np.nan, np.float32), np.zeros(n + 1), np.full(n, 9999.)
    for i in range(n):
        S[i + 1] = S[i] + C[i]
    avg = lambda i, k: (S[i + 1] - S[i + 1 - k]) / k
    for i in range(21, n):
        ago[i] = 0 if avg(i, 5) > avg(i, 20) and not avg(i - 1, 5) > avg(i - 1, 20) else ago[i - 1] + 1
    for q, i in enumerate(at):
        x, y, m20 = X[q], Y[q], avg(i, 20)
        old, k = F.top(C, i, 750)
        x[0], x[2], x[3], x[4] = C[i] / old - 1, avg(i, 5) / m20 - 1, ago[i], F.top(C, i, 60)[0] / F.low(C, i, 60)[0] - 1
        if i >= 239:
            a, b = avg(i, 120), avg(i, 240)
            x[1] = (0 if a > b else 1 if m20 > b else 4) if m20 > a else (2 if m20 > b else 3 if a > b else 5)
        if i >= n - 1 or D[i + 1] != D[i] + 1:
            continue
        j = i
        for g, z in enumerate((60, 120, 250)):
            if D[i] + z < ndays:
                while j < n - 1 and D[j] < D[i] + z:
                    j += 1
                y[g] = C[j] / O[i + 1] - 1
        half = C[k:i + 1].min()
        half += (old - half) / 2
        far, near = -1, -1  # 3년 최고 종가와 절반에 처음 닿은 날
        for j in range(i + 1, n):
            if D[j] > D[i] + 500:
                break
            if near < 0 and H[j] >= half:
                near = D[j] - D[i]
            if H[j] >= old:
                far = D[j] - D[i]
                break
        if D[i] + 250 < ndays:
            y[3], y[5] = 0 < far <= 250, 0 < near <= 250
        if D[i] + 500 < ndays:
            y[4] = far > 0
    return X, Y


def part(a):
    lo, hi = a
    c, d, g = get("c", True), get("d", True), {k: get(k, True) for k in (*F.RAW, "bad")}
    at = np.nonzero((c >= lo) & (c < hi))[0]
    at, out = at[np.argsort(c[at], kind="stable")], []
    for i in np.split(at, np.nonzero(np.diff(c[at]))[0] + 1) if len(at) else []:
        s = F.tape(int(c[i[0]]), g)
        out.append((i, *shape(s["D"], s["O"], s["H"], s["C"], np.searchsorted(s["D"], d[i]), len(rows().days), len(SHAPE), len(LATER))))
    return [np.concatenate(z) for z in zip(*out)] if out else None


def shapes(pool):
    e = np.linspace(0, get("Close", True).shape[1], 41).astype(int)
    at, X, Y = (np.concatenate(z) for z in zip(*filter(None, pool.imap_unordered(part, list(zip(e[:-1], e[1:])), 1))))
    for names, a in (([f"f_{k}" for k in SHAPE], X), ([f"y_{k}" for k in LATER], Y)):
        for j, k in enumerate(names):
            v = np.empty(len(at), np.float32)
            v[at] = a[:, j]
            put(k, v)


def mates():
    """결과마다 비슷한 종목의 평균 (s_)"""
    R, n = rows(), np.diff(rows().start)

    def cut(v, k):
        o, r = np.lexsort((v, R.d)), np.empty(len(R.d))
        r[o] = np.arange(len(R.d)) - R.start[R.d[o]]
        return np.minimum((r * k / np.maximum(n[R.d], 1)).astype(int), k - 1)
    key = R.d.astype(np.int64) * 36 + np.digitize(R.f("h750"), [-.45, -.2]) * 12 + cut(R.f("vol60"), 3) * 4 + cut(R.f("lcap"), 4)
    for k in ("r20", *LATER):
        v = np.clip(get(f"y_{k}").astype(float), None, 5.)
        q = R.buy & np.isfinite(v)
        put(f"s_{k}", (np.bincount(key[q], v[q], key.max() + 1) / np.maximum(np.bincount(key[q], minlength=key.max() + 1), 1)).astype(np.float32)[key])


# ── 2. 점수 ───────────────────────────────────────────────────────
def stand():
    """[떨어지고 횡보하는 종목, 그 가운데 정배열이고 돌파한 지 20거래일 안인 종목(후보), 정배열이지만 5일선이 아직 아래인 종목(기다리는 종목)]"""
    f = rows().f
    flat, up = (f("h750") <= -.30) & (f("cb60") <= .40) & np.isfinite(f("line")), f("gap") > 0
    return flat, flat & (f("line") == 0) & up & (f("cd") <= 20), flat & (f("line") == 0) & ~up


def mark():
    """후보와 기다리는 종목의 점수. [평균과 표준편차, 0~100으로 바꾸는 눈금]도 돌려준다"""
    R, (_, hit, wait) = rows(), stand()
    i, n = np.nonzero((hit | wait) & R.span(OLD[0], LAST))[0], len(R.days)
    part = np.array([sum(w * (get(f"q_{k}", True)[i].astype(float) / 125 - 1) for k, w in v.items()) / len(v) for v in THEMES.values()])
    s = get("score").astype(float)
    sd = np.sqrt(np.bincount(R.d, np.nan_to_num(s) ** 2, n) / np.maximum(np.bincount(R.d, np.isfinite(s), n), 1))
    flow, base = s[i] / sd[R.d[i]], hit[i] & (R.year[i] <= OLD[1])  # 세력찾기 점수는 그날 살핀 종목의 표준편차가 1이 되게 맞춘다
    scale = [part[:, base].mean(1).tolist(), float(part.sum(0)[base].std()), float(flow[base].mean()), float(flow[base].std())]
    v = np.full(len(R.d), np.nan)
    v[i] = (part.sum(0) - sum(scale[0])) / scale[1] + (flow - scale[2]) / scale[3]
    old = np.sort(v[i[base]])
    put("v", v)
    put("p", (100 * np.searchsorted(old, v) / len(old)).astype(np.float32))
    return {"cost": COST, "themes": THEMES, "scale": [[round(x, 4) for x in scale[0]], *(round(x, 4) for x in scale[1:])], "grades": [round(float(x), 4) for x in np.quantile(old, np.linspace(0, 1, 201))]}


# ── 3. 그 뒤 얼마나 올랐나 ──────────────────────────────────────────────
def fresh(mask):
    """목록에 새로 오른 줄: 앞선 20거래일 동안 목록에 없던 종목. 다음 날 살 수 있었던 것만"""
    R, i = rows(), np.nonzero(mask)[0]
    i = i[np.lexsort((R.d[i], R.c[i]))]
    i = i[np.r_[True, (np.diff(R.c[i]) != 0) | (np.diff(R.d[i]) > 20)]] if len(i) else i
    return np.sort(i[R.buy[i]])


def result(i):
    """[건수, [20·60·120·250거래일 뒤 평균 수익률], [같은 동안의 코스피], [이익이 난 비율], [가운데 값], [1년 안에 3년 최고 종가에 닿은 비율, 2년 안, 1년 안에 절반을 되찾은 비율]] (비용을 뺀 %)"""
    R, o, c = rows(), rows().idx[0], rows().idx[1]
    out = [len(i), [], [], [], []]
    for h in AFTER:
        r = get(f"y_r{h}")[i].astype(float)
        q = np.isfinite(r)
        net, k = 100 * ((1 + r[q]) * (1 - COST / 2) ** 2 - 1), 100 * (c[R.d[i][q] + h] / o[R.d[i][q] + 1] - 1)
        for a, x in zip(out[1:], (net.mean(), k.mean(), 100 * (net > 0).mean(), np.median(net))):
            a.append(round(float(x), 1))
    return [*out, [round(100 * float(np.nanmean(get(f"y_{k}")[i])), 1) for k in ("hit250", "hit500", "half250")]]


def tables():
    R, (flat, hit, wait), p = rows(), stand(), get("p")
    out = {}
    for key, span in (("old", OLD), ("new", NEW)):
        al = R.span(*span)
        new, wn = fresh(hit & al), fresh(wait & al)
        out[key] = {"all": result(new), "bands": [result(new[(p[new] >= a) & (p[new] < b)]) for a, b in BANDS], "wait": [result(wn[(p[wn] >= a) & (p[wn] < b)]) for a, b in ((80, 101), (50, 80), (0, 50))]}
        out[key]["near"] = result(fresh(flat & (R.f("line") == 1) & al))  # 120일선만 아직 240일선 아래인 종목
        # 비슷한 종목이 3년 최고 종가로 돌아간 비율
        out[key]["mates"] = [round(100 * float(np.nanmean(np.where(np.isfinite(get(f"y_{k}")[new]), get(f"s_{k}")[new], np.nan))), 1) for k in ("hit250", "hit500", "half250")]
        # 평균선이 늘어선 여섯 가지 모습: 5일선이 20일선을 넘은 지 20일 안, 아직 아래. 20거래일 뒤 비슷한 종목과의 차이, 한 해마다
        e = lambda m: (lambda i: [len(i), round(100 * float(np.nanmean(np.clip(get("y_r20")[i], None, 5) - get("s_r20")[i])), 2)])(np.sort((lambda i: i[F.first(R.c[i], R.d[i], 20)])((lambda i: i[np.lexsort((R.d[i], R.c[i]))])(np.nonzero(m & al & flat & R.buy)[0]))))
        up, line = R.f("gap") > 0, R.f("line")
        out[key]["line"] = [[e((line == k) & up & (R.f("cd") <= 20)), e((line == k) & ~up)] for k in range(6)]
    out["year"] = {}
    new = fresh(hit & R.span(OLD[0], LAST))
    # 코스피가 1년 고점에서 10% 안, 10~20%, 20% 넘게 내려와 있을 때 새로 오른 후보 [모두, 80점 이상]
    k = pd.Series(R.idx[1])
    dd = (k / k.rolling(250, min_periods=1).max() - 1).values[R.d[new]]
    out["mood"] = [[result(new[m]), result(new[m & (p[new] >= 80)])] for m in (dd > -.1, (dd <= -.1) & (dd > -.2), dd <= -.2)]
    # 기다리는 종목이 정배열인 채로 5·10·20거래일 안에 돌파한 비율
    i, at = fresh(wait & R.span(OLD[0], LAST)), np.sort((R.c.astype(np.int64) * 10000 + R.d)[(R.f("line") == 0) & (R.f("cd") == 0)])
    me = R.c[i].astype(np.int64) * 10000 + R.d[i]
    far = at[np.minimum(np.searchsorted(at, me + 1), len(at) - 1)] - me
    out["cross"] = [round(float(100 * ((far > 0) & (far <= h)).mean())) for h in (5, 10, 20)]
    for y in range(OLD[0], LAST + 1):
        i = new[R.year[new] == y]
        j = i[np.isfinite(get("y_r20")[i])]
        k = 100 * (R.idx[1][R.d[j] + 20] / R.idx[0][R.d[j] + 1] - 1)
        good, net = p[j] >= 80, 100 * ((1 + get("y_r20")[j].astype(float)) * (1 - COST / 2) ** 2 - 1)
        out["year"][y] = [len(i), *(round(float(x), 1) for x in (net.mean(), k.mean())), int(good.sum()), *(round(float(x[good].mean()), 1) if good.any() else None for x in (net, k))]
    return out


# ── 4. 1~5위를 한 달씩 사고팔아 보기 ───────────────────────────────────────
def ranks(mask, by):
    """날마다 by가 큰 차례 (1, 2, …). mask가 아니면 빈칸"""
    R, i = rows(), np.nonzero(mask)[0]
    i, r = i[np.lexsort((-by[i], R.d[i]))], np.full(len(R.d), np.nan, np.float32)
    r[i] = np.arange(len(i)) - np.searchsorted(R.d[i], R.d[i]) + 1
    return r


def job(a):
    """1~5위면 다음 날 시가에 사서 20거래일 뒤에 판다(그때도 1~5위면 밀려날 때까지 둔다). 종가가 산 값보다 15% 넘게 내려가면 다음 날 판다"""
    kind, span, key, seed = a
    R, hit, by, rg = rows(), stand()[1], get("v"), np.random.default_rng(seed)
    if kind == "some":  # 대상 종목을 무작위로 4분의 3만 남긴다
        hit = hit & (rg.random(len(R.codes)) < .75)[R.c]
    if kind == "blind":  # 모습만 보고 무작위로 고른다
        by = rg.random(len(R.d))
    key = {"n": SLOTS, "stop": STOP, **key}
    r = -ranks(hit & R.span(*span), by)
    x = F.run(span, r, hit, out=-key["n"], cost=key.pop("cost", COST), least=key.pop("least", HOLD), **key)
    return x if kind == "main" else x["year"]


def report(pool, rule):
    R, r1 = rows(), lambda x: round(float(x), 1)
    tests = {"base": {}, "cost1": {"cost": .01}, "close": {"how": "close"}, "late": {"how": "late"}, "ten": {"n": 10}, "nostop": {"stop": 0.}, "h10": {"least": 10}, "h60": {"least": 60}}
    todo = [("main", s, v, 0) for s in (OLD, NEW) for v in tests.values()]
    todo += [(k, s, {}, i) for k in ("some", "blind") for s in (OLD, NEW) for i in range(24)]
    got = {}
    for a, x in zip(todo, pool.imap(job, todo, 1)):
        got.setdefault((a[0], a[1], str(a[2])), []).append(x)
    out = {"made": str(pd.Timestamp.today().date()), **tables()}
    for key, span in (("old", OLD), ("new", NEW)):
        V = {k: got["main", span, str(v)][0] for k, v in tests.items()}
        b = V["base"]
        net, o = b["net"], np.argsort(b["net"])[::-1]
        line = lambda i: [str(R.names[int(b["log"][i][0])]), *(str(R.days[int(x)]) for x in b["log"][i][1:3]), r1(net[i])]
        total = np.log1p(b["year"] / 100) * len(b["years"])
        less = lambda k: r1(100 * (np.exp((total - np.log1p(net[o[:k]] / 100 / SLOTS).sum()) / len(b["years"])) - 1))  # 가장 많이 번 k건을 빼면
        out[key] |= {"span": list(span), **{k: r1(b[k]) for k in ("year", "kospi", "kosdaq", "dd")}, "years": {y: [r1(x) for x in v] for y, v in b["years"].items()}, "without": [less(1), less(3), less(10)],
                     "tests": {k: [r1(v["year"]), r1(v["dd"])] for k, v in V.items()}, "trade": {"n": len(net), "win": r1(100 * (net > 0).mean()), "avg": r1(net.mean()), "mid": r1(np.median(net)), "best": [line(i) for i in o[:5]], "worst": [line(i) for i in o[::-1][:5]]},
                     **{k: [r1(q) for q in (np.mean(x), min(x), max(x), 100 * np.mean(np.array(x) > b["kospi"]))] for k in ("some", "blind") for x in [got[k, span, "{}"]]}}
    # 올해 목록에 오른 종목: 사이트가 이어서 수익률을 잰다. listed는 마지막으로 목록에 있던 날
    hit, p = stand()[1], get("p")
    new, i = fresh(hit & R.span(LAST - 1, LAST)), np.nonzero(hit & (R.d >= len(R.days) - 21))[0]
    out["past"] = [[str(R.codes[R.c[j]]), str(R.names[R.c[j]]), str(R.days[R.d[j]]), r1(p[j])] for j in new[R.year[new] == LAST]]
    out["listed"] = {str(R.codes[R.c[j]]): str(R.days[R.d[j]]) for j in i}
    # 하루에 몇 종목이 목록에 있었나
    day = np.bincount(R.d[hit], minlength=len(R.days))
    when = np.array([int(x[:4]) for x in R.days])
    out["daily"] = {y: r1(day[when == y].mean()) for y in range(OLD[0], LAST + 1)}
    with open(os.path.join(HERE, "low.json"), "w", encoding="utf-8") as f:
        json.dump({**out, "rule": rule}, f, ensure_ascii=False, separators=(",", ":"))
    return out


def same(rule, n=300):
    """사이트의 계산(low.py)이 여기서 쓴 계산과 같은지"""
    sys.path.insert(0, os.path.dirname(HERE))
    import low
    R, g, far = rows(), {k: get(k, True) for k in (*F.RAW, "bad")}, 0
    flat, hit, wait = stand()
    al = R.span(2010, LAST)
    for m, want in ((hit, 4), (wait, 3), (flat & ~hit & ~wait, None), (~flat, None)):
        for i in np.random.default_rng(0).choice(np.nonzero(m & al & np.isfinite(R.f("line")))[0], n, False):
            s = F.tape(R.c[i], g)
            C = s["C"][:np.searchsorted(s["D"], R.d[i]) + 1].tolist()
            step, wide, ago, _ = low.stage(C, max(C[-750:]) / C[-1])
            got = 4 if step == 4 else 3 if step == 3 and ago is None else None
            if got != want or want == 4 and ago != R.f("cd")[i]:
                raise SystemExit(f"사이트의 계산과 다릅니다: {R.codes[R.c[i]]} {R.days[R.d[i]]} {got} {want}")
            if want:
                s = get("score")[R.start[R.d[i]]:R.start[R.d[i] + 1]]
                v, _ = low.points({k: float(get(f"q_{k}", True)[i]) for t in THEMES.values() for k in t}, float(get("score")[i]) / float(np.sqrt(np.nanmean(s.astype(float) ** 2))), rule) if np.isfinite(get("score")[i]) else (get("v")[i], 0)
                far = max(far, abs(v - get("v")[i]), abs(low.grade(v, rule) - get("p")[i]) / 100)
    print(f"사이트 계산과 견줌: 모습 {4 * n}건이 모두 같고, 점수의 가장 큰 차이 {far:.1e}", flush=True)


def seed():
    """사이트 시세보다 앞선 3년의 최고 종가를 이어 셀 자료 → low_seed.json.gz. 지금 상장된 보통주마다 마지막 날에서 거꾸로 볼 때 차례로 더 높아지는 종가 [며칠 전, 마지막 종가의 몇 배, …]"""
    R, g, out = rows(), {k: get(k, True) for k in (*F.RAW, "bad")}, {}
    with gzip.open(os.path.join(HERE, "flow_seed.json.gz"), "rt", encoding="utf-8") as f:
        keep = set(json.load(f)["rows"])
    for j, c in enumerate(R.codes):
        s = F.tape(j, g) if c in keep else None
        if s:
            v, top, near = s["C"][::-1][:750], 0, len(s["D"]) - np.searchsorted(s["D"], len(R.days) - 100)
            out[c] = []
            for k, x in enumerate(v):
                if x > top:
                    top = x
                    if k >= near:  # 최근 100거래일은 사이트 시세로 늘 알 수 있다 (low.RECENT)
                        out[c] += [k, float(f"{x / v[0]:.5g}")]
    with open(os.path.join(HERE, "low_seed.json.gz"), "wb") as f, gzip.GzipFile("", "wb", 9, f, mtime=0) as z:
        z.write(json.dumps({"d": str(R.days[-1]), "rows": out}, separators=(",", ":")).encode())


def main(folder, work, fill=False):
    t0 = time.time()
    say = lambda x: print(f"{time.time() - t0:5.0f}초 {x}", flush=True)
    F.prepare(folder, work, say)
    if not F.done(f"y_{LATER[-1]}"):
        with F.Pool(4) as pool:
            shapes(pool)
        F.kept.clear()
    say("모습과 결과")
    if not F.done(f"s_{LATER[-1]}"):
        F.place("h750")
        mates()
    say("비슷한 종목의 평균")
    rule = mark()
    say("점수 " + json.dumps(rule["scale"]))
    with F.Pool(4) as pool:
        out = report(pool, rule)
    say("성적 " + json.dumps({k: [out[k][q] for q in ("year", "kospi", "kosdaq", "dd", "without", "some", "blind")] for k in ("old", "new")}))
    same(rule)
    if fill:
        seed()
        say("3년 최고 종가")


if __name__ == "__main__":
    main(*sys.argv[1:3], "--seed" in sys.argv)
