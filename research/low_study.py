#!/usr/bin/env python3
"""저점돌파 찾기의 조건·점수 만들기와 검증 (코스피·코스닥의 모든 보통주). 결과: low.json (--seed: low_seed.json.gz)

준비: pip install numpy pandas pyarrow numba lightgbm
실행: python3 research/low_study.py <자료 폴더> <작업 폴더> [--seed]   (폴더는 flow_study.py와 같은 것을 쓴다. 그쪽 단계가 끝나 있으면 코어 4개로 약 1분)

찾는 모습: 주가가 높았던 종목이 크게 떨어진 뒤, 낮은 자리에서 오래 횡보하다가 그 횡보 구간을 위로 뚫고 나온 것
1. 떨어짐: 돌파한 날의 종가가 3년(750거래일) 최고 종가보다 30% 넘게 아래
2. 횡보: 종가가 가장 높은 종가에서 25% 아래까지의 띠 안에 120거래일 넘게 머묾. 띠 아래로 벗어난 날은 열에 하나까지 봐준다(zone)
3. 돌파: 종가가 그 띠의 가장 높은 종가(돌파선)를 넘음. 앞선 20거래일 안에 다른 돌파가 없던 첫 돌파만 센다
4. 후보: 돌파한 지 20거래일 안이고 지금도 돌파선 위. 기다리는 종목: 아직 돌파하지 않았고 돌파선 아래 5% 안
평균선의 순서(정배열)는 보지 않는다. 대상은 세력찾기와 같다(시가총액 300억 원, 20일 평균 거래대금 3억 원 이상, 관리·환기종목과 스팩 제외).

점수: 다섯 주제(THEMES)를 -1~1로 재어 더한 값과 세력찾기 점수(flow_study.py가 두 해마다 그 전 자료로만 새로 배운 것)를 각각 표준화해 더한다.
  화면의 0~100은 2007~2020년에 후보이던 줄 가운데 아래에서 몇 %인지다.

검증: 조건과 점수는 2003~2020년만 보고 정한 뒤에 2021~2026년을 열었다. 다만 앞선 두 방식(평균선의 정배열과 5일선이 20일선을 넘는 것을 보던 것)을 시험하며 이 기간을 본 적이 있다.
- 2020년까지: 60~119거래일 횡보한 구간의 돌파는 비슷한 종목보다 못했고, 120거래일부터 나았다. 5일선이 20일선을 넘는 날에 맞춰도 나아지지 않았다.
  횡보하는 내내 정배열이 깨지지 않은 후보는 20년 동안 16건뿐이고, 깨졌거나 아예 정배열이 아니던 종목도 2021년까지는 비슷한 종목보다 나아서 조건에 넣지 않았다.
  띠의 폭을 20·30%로, 기간을 90·180거래일로 바꿔도 같은 쪽이다. 회사 크기(1,000억·3,000억 원)로 거르면 나빠져 넣지 않았다.
- 2021~2026년: 점수는 좋은 종목과 나쁜 종목을 갈랐다(반년 뒤 80점 이상과 20점 미만이 2021년 21.3%와 -1.7%, 2022년부터 -0.1%와 -13.6%). 하지만 1~5위를 굴린 결과는 한 해 7.5%로
  코스피(10.8%)에 뒤졌고, 2022년부터는 원래 주가로 돌아간 비율도 비슷한 종목과 같았다(25.3%, 26.7%). 그래서 사고파는 목록이 아니라 지켜볼 목록으로 보여준다.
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

COST, SLOTS, HOLD = .006, 5, 250
FALL, BAND, SLIP, LONG, MOST, FRESH, NEAR = .30, .25, .10, 120, 250, 20, .05  # 떨어진 정도, 띠의 폭, 벗어나도 되는 날, 횡보로 보는 가장 짧은 기간과 세는 한도, 후보로 두는 날수, 기다리는 종목의 거리
UP, DOWN = 1 + 1e-6, 1 - 1e-6  # 이어 붙인 가격의 소수점 오차를 넘어설 때만 높다, 낮다고 본다
OLDER = 120  # 사이트 시세의 첫날 앞으로 더 이어 줄 종가의 날수
# q_*: 그날 살핀 종목 안의 순위(0~250). over 돌파선에서 위로 떨어진 정도(0% → 250, 20% → 0), base 횡보한 날수(120일 → 0, 250일 → 250), peak 3년 최고 종가가 며칠 전인지(150일 → 0, 650일 → 250)
THEMES = {"지난 1년이 조용했는지": {"turn250": -1, "vol120": -1, "nbig250": -1}, "요즘 과열되지 않았는지": {"turn20": -1, "vol20": -1, "max20": -1},
          "돌파가 급하지 않았는지": {"r5": -1, "over": 1}, "오래 횡보했는지": {"base": 1}, "고점이 오래전인지": {"peak": 1}}
# 3년 최고 종가 대비, 그것이 며칠 전인지, 1 후보 2 기다리는 종목, 첫 돌파를 한 지 며칠, 돌파선/종가, 횡보한 날수, 횡보를 60거래일부터 셀 때 후보라면 그 날수, 오늘 정배열(20일선 > 120일선 > 240일선)인지, 후보가 횡보하는 동안 정배열이던 날의 비율(%)
SHAPE = "h750 peak hit ago line base short even kept".split()
LATER = "r60 r120 r250 hit250 hit500".split()  # 그 뒤의 등락률, 1년·2년 안에 3년 최고 종가에 닿았는지
DEPTH = [-.7, -.6, -.5, -.45, -.4, -.35, -.3, -.2]
BANDS = ((80, 101), (50, 80), (20, 50), (0, 20))
KEPT = ((100, 101), (50, 100), (1e-6, 50), (-1, 1e-6))  # 횡보하는 동안 정배열이 한 번도 깨지지 않음, 깨졌지만 절반 넘게 정배열, 절반이 안 되게 정배열, 하루도 정배열이 아님
ERAS = (OLD, (NEW[0], NEW[0]), (NEW[0] + 1, LAST))  # 2021년은 후보가 몰렸고 결과도 유난히 좋아 그 뒤와 따로 본다
AFTER = (20, 60, 120, 250)


# ── 1. 모습과 그 뒤의 결과 ────────────────────────────────────────────
@nb.njit(cache=True)
def zone(C, e):
    """e번째 날에서 거꾸로 센 횡보 구간 [날수, 그동안의 가장 높은 종가]. 그 값에서 25% 아래까지를 띠로 보고, 띠 아래로 벗어난 날이 10%까지인 가장 긴 기간을 고른다"""
    top = line = cut = 0.
    out = best = 0
    for k in range(min(MOST, e + 1)):
        v = C[e - k]
        if v > top:
            top, cut, out = v, v * (1 - BAND) * DOWN, 0
            for m in range(k + 1):
                out += C[e - m] < cut
        else:
            out += v < cut
        if out > SLIP * MOST:
            break
        if out <= SLIP * (k + 1):
            best, line = k + 1, top
    return best, line


@nb.njit(cache=True)
def breaks(C, least):
    """날마다 횡보 구간을 돌파했으면 [그 앞의 횡보한 날수, 돌파선]"""
    base, line = np.zeros(len(C), np.int64), np.zeros(len(C))
    for i in range(least, len(C)):
        if C[i] > C[i - least:i].max() * UP:
            b, t = zone(C, i - 1)
            if b >= least and C[i] > t * UP:
                base[i], line[i] = b, t
    return base, line


@nb.njit(cache=True)
def first(C, i, k, old, base, line):
    """i번째 날에 후보라면 [돌파한 지 며칠, 돌파선, 횡보한 날수]. k·old: 3년 최고 종가의 자리와 값"""
    for j in range(i, max(-1, i - FRESH - 1), -1):
        if base[j] and not base[max(0, j - FRESH):j].any():  # 앞선 20거래일 안에 다른 돌파가 없던 돌파
            if k < j and C[j] <= old * (1 - FALL) * UP and C[i] >= line[j] * DOWN:  # 돌파한 뒤에 3년 최고 종가를 넘어선 종목은 이미 돌아간 것이다
                return i - j, line[j], base[j]
            break
    return -1, 0., 0


@nb.njit(cache=True)
def shape(D, O, H, C, at, ndays, nx, ny):
    """거래가 있던 날만 이은 한 종목에서, at번째 거래일마다 [모습 SHAPE], [결과 LATER]"""
    n = len(C)
    X, Y, S = np.full((len(at), nx), np.nan, np.float32), np.full((len(at), ny), np.nan, np.float32), np.zeros(n + 1)
    for i in range(n):
        S[i + 1] = S[i] + C[i]
    even = np.zeros(n + 1, np.int64)  # 정배열이던 날수를 처음부터 더한 것
    for i in range(n):
        even[i + 1] = even[i]
        if i >= 239 and (S[i + 1] - S[i - 19]) / 20 > (S[i + 1] - S[i - 119]) / 120 > (S[i + 1] - S[i - 239]) / 240:
            even[i + 1] += 1
    (base, line), (base2, line2) = breaks(C, LONG), breaks(C, LONG // 2)
    for q, i in enumerate(at):
        x, y, old, k = X[q], Y[q], C[i], i
        for j in range(i - 1, max(-1, i - 750), -1):
            if C[j] > old * UP:
                old, k = C[j], j
        x[0], x[1], x[2] = C[i] / old - 1, i - k, 0
        ago, t, b = first(C, i, k, old, base, line)
        if ago >= 0:
            x[2], x[3], x[4], x[5] = 1, ago, t / C[i], b
            j = i - ago  # 돌파한 날
            if j - b >= 239:
                x[8] = 100 * (even[j] - even[j - b]) / b
        elif C[i] <= old * (1 - FALL) * UP and not base[max(0, i - FRESH):i + 1].any():
            b, t = zone(C, i)
            if b >= LONG and t <= C[i] / (1 - NEAR) * UP:
                x[2], x[4], x[5] = 2, t / C[i], b
        ago, t, b = first(C, i, k, old, base2, line2)
        if ago >= 0:
            x[6] = b
        if i >= 239:
            x[7] = even[i + 1] - even[i]
        if i >= n - 1 or D[i + 1] != D[i] + 1:
            continue
        j = i
        for g, z in enumerate((60, 120, 250)):
            if D[i] + z < ndays:
                while j < n - 1 and D[j] < D[i] + z:
                    j += 1
                y[g] = C[j] / O[i + 1] - 1
        far = -1
        for j in range(i + 1, n):
            if D[j] > D[i] + 500:
                break
            if H[j] >= old * DOWN:
                far = D[j] - D[i]
                break
        for g, z in ((3, 250), (4, 500)):
            if D[i] + z < ndays:
                y[g] = 0 < far <= z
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
    e = np.linspace(0, get("Close", True).shape[1], 161).astype(int)
    at, X, Y = (np.concatenate(z) for z in zip(*filter(None, pool.imap_unordered(part, list(zip(e[:-1], e[1:])), 1))))
    for names, a in (([f"y_{k}" for k in LATER], Y), ([f"f_{k}" for k in SHAPE], X)):
        for j, k in enumerate(names):
            v = np.empty(len(at), np.float32)
            v[at] = a[:, j]
            put(k, v)


def mates():
    """결과마다 비슷한 종목의 평균 (s_): 같은 날 떨어진 정도 9칸 x 변동성 3칸 x 시가총액 3칸이 같은 종목"""
    R, n = rows(), np.diff(rows().start)

    def cut(v, k):
        o, r = np.lexsort((v, R.d)), np.empty(len(R.d))
        r[o] = np.arange(len(R.d)) - R.start[R.d[o]]
        return np.minimum((r * k / np.maximum(n[R.d], 1)).astype(int), k - 1)
    key = R.d.astype(np.int64) * 81 + np.digitize(R.f("h750"), DEPTH) * 9 + cut(R.f("vol60"), 3) * 3 + cut(R.f("lcap"), 3)
    for k in ("r20", *LATER):
        v = np.clip(get(f"y_{k}").astype(float), None, 5.)
        q = R.buy & np.isfinite(v)
        put(f"s_{k}", (np.bincount(key[q], v[q], key.max() + 1) / np.maximum(np.bincount(key[q], minlength=key.max() + 1), 1)).astype(np.float32)[key])


# ── 2. 점수 ───────────────────────────────────────────────────────
def hits():
    """[후보, 기다리는 종목]"""
    return rows().f("hit") == 1, rows().f("hit") == 2


def gauge(line, base, peak):
    """순위가 아닌 세 가지를 순위와 같은 0~250의 눈금으로"""
    fit = lambda x: 250 * np.clip(x.astype(float), 0, 1)
    return {"over": fit(1 - (1 / line - 1) / .20), "base": fit((base - LONG) / (MOST - LONG)), "peak": fit((peak - 150) / 500)}


def mark():
    """후보와 기다리는 종목의 점수. [평균과 표준편차, 0~100으로 바꾸는 눈금]도 돌려준다"""
    R, (hit, wait) = rows(), hits()
    i, n, f = np.nonzero((hit | wait) & R.span(OLD[0], LAST))[0], len(R.days), R.f
    own = gauge(*(f(k)[i] for k in ("line", "base", "peak")))
    part = np.array([sum(w * ((own[k] if k in own else get(f"q_{k}", True)[i].astype(float)) / 125 - 1) for k, w in v.items()) / len(v) for v in THEMES.values()])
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


# ── 3. 그 뒤 어떻게 됐나 ──────────────────────────────────────────────
@nb.njit(cache=True)
def walk(D, O, H, C, i, old, stop, most):
    """다음 날 시가에 산 뒤 [1 원래 주가에 닿음 / 2 종가가 stop 아래로 무너짐 / 0 most거래일 동안 둘 다 아님, 걸린 날수, 수익률]. 무너지면 그다음 날 시가에 판다"""
    n, p = len(C), O[i + 1]
    for j in range(i + 1, n):
        if H[j] >= old * DOWN:
            return 1., D[j] - D[i], max(old, O[j]) / p - 1
        if C[j] < stop * DOWN:
            return 2., D[j] - D[i], (O[j + 1] if j + 1 < n else C[j]) / p - 1
        if D[j] - D[i] >= most:
            break
    return 0., min(D[j] - D[i], most), C[j] / p - 1


def goes(a):
    """a: 줄 번호들. 원래 주가와 무너지는 선(돌파선의 25% 아래)까지의 결과"""
    i, most = a
    R, g, out = rows(), {k: get(k, True) for k in (*F.RAW, "bad")}, np.zeros((len(i), 3), np.float32)
    old, stop = 1 / (1 + R.f("h750")[i].astype(float)), R.f("line")[i].astype(float) * (1 - BAND)
    for c in np.unique(R.c[i]):
        s = F.tape(int(c), g)
        for e in np.nonzero(R.c[i] == c)[0]:
            j = int(np.searchsorted(s["D"], R.d[i[e]]))
            out[e] = walk(s["D"], s["O"], s["H"], s["C"], j, s["C"][j] * old[e], s["C"][j] * stop[e], most)
    return out


def fresh(mask):
    """목록에 새로 오른 줄: 앞선 20거래일 동안 목록에 없던 종목. 다음 날 살 수 있었던 것만"""
    R, i = rows(), np.nonzero(mask)[0]
    i = i[np.lexsort((R.d[i], R.c[i]))]
    i = i[np.r_[True, (np.diff(R.c[i]) != 0) | (np.diff(R.d[i]) > FRESH)]] if len(i) else i
    return np.sort(i[R.buy[i]])


one = lambda x: round(float(x), 1) if np.isfinite(x) else None


def result(i, end):
    """n 건수, r 20·60·120·250거래일 뒤 평균 수익률, k 같은 동안의 코스피, m 비슷한 종목, w 이익이 난 비율 (비용을 뺀 %)
    back 1년·2년 안에 원래 주가(3년 최고 종가)에 닿은 비율, mate 비슷한 종목이 닿은 비율
    end 2년이 지난 것만: [원래 주가에 먼저 닿은 비율, 횡보 구간 아래로 먼저 무너진 비율, 둘 다 아닌 비율, 그렇게 팔았을 때의 평균 수익률, 평균 날수, 건수]"""
    R, out = rows(), {"n": len(i), "r": [], "k": [], "m": [], "w": [], "back": [], "mate": []}
    net = lambda r: 100 * ((1 + np.clip(r, None, 5)) * (1 - COST / 2) ** 2 - 1)
    for h in AFTER:
        r = get(f"y_r{h}")[i].astype(float)
        q = np.isfinite(r)
        for k, x in (("r", net(r[q])), ("k", 100 * (R.idx[1][R.d[i][q] + h] / R.idx[0][R.d[i][q] + 1] - 1)), ("m", net(get(f"s_r{h}")[i][q])), ("w", 100. * (net(r[q]) > 0))):
            out[k].append(one(x.mean()) if q.any() else None)
    for k in ("hit250", "hit500"):
        y = get(f"y_{k}")[i].astype(float)
        q = np.isfinite(y)
        out["back"].append(one(100 * y[q].mean()) if q.any() else None)
        out["mate"].append(one(100 * get(f"s_{k}")[i][q].mean()) if q.any() else None)
    e = end[i][R.d[i] + 500 < len(R.days)]
    out["end"] = [*(one(100 * (e[:, 0] == k).mean()) for k in (1, 2, 0)), one(net(e[:, 2]).mean()), one(e[:, 1].mean()), len(e)] if len(e) else None
    return out


def ends(pool, new):
    """새 후보마다 walk의 결과 (줄 번호로 찾는 표)"""
    R, out = rows(), np.full((len(rows().d), 3), np.nan, np.float32)
    o = new[np.argsort(R.c[new], kind="stable")]
    todo = np.array_split(o, 32)
    for i, x in zip(todo, pool.map(goes, [(i, 500) for i in todo], 1)):
        out[i] = x
    return out


def tables(pool, eras):
    R, (hit, wait), p, f = rows(), hits(), get("p"), rows().f
    new = fresh(hit & R.span(eras[0][0], eras[-1][1]))
    end, now = ends(pool, new), lambda a, b: new[R.span(a, b)[new]]
    cut = lambda i, v, bands: [result(i[(v[i] >= a) & (v[i] < b)], end) for a, b in bands]
    fall, brief = -100 * f("h750"), lambda i: {k: v for k, v in result(i, end * np.nan).items() if k != "end"}
    long = [fresh((f("short") >= a) & (f("short") < b)) for a, b in ((60, 120), (120, 180), (180, 250), (250, 999))]  # 횡보를 60거래일부터 세었을 때
    out = {"eras": [{"span": list(s), "all": result(now(*s), end), "bands": cut(now(*s), p, BANDS)} for s in eras], "bands": cut(new, p, BANDS),
           "depth": cut(new, fall, ((0, 30), (30, 40), (40, 50), (50, 60), (60, 101))), "deep": [cut(new[p[new] >= 50], fall, ((0, 40), (40, 50), (50, 101))), cut(new[p[new] < 50], fall, ((0, 40), (40, 50), (50, 101)))],
           "base": [[brief(x[R.span(*s)[x]]) for x in long] for s in eras], "even": [cut(now(*s), f("even"), ((1, 2), (0, 1))) for s in eras], "kept": [cut(now(*s), f("kept"), KEPT) for s in eras], "wait": [result(x[R.span(*s)[x]], end * np.nan) | {"end": None} for x in [fresh(wait)] for s in eras]}
    # 후보가 나온 날 코스피가 1년 고점에서 얼마나 내려와 있었는지
    k = pd.Series(R.idx[1])
    drop = -100 * (k / k.rolling(250, min_periods=1).max() - 1).values[R.d]
    out["mood"] = cut(new, drop, ((-1, 10), (10, 20), (20, 101)))
    # 기다리는 종목이 10·20·60거래일 안에 돌파해 후보가 된 비율
    at, i = np.sort((R.c.astype(np.int64) * 10000 + R.d)[hit]), fresh(wait & R.span(eras[0][0], eras[-1][1]))
    me = R.c[i].astype(np.int64) * 10000 + R.d[i]
    far = at[np.minimum(np.searchsorted(at, me + 1), len(at) - 1)] - me
    out["cross"] = [round(float(100 * ((far > 0) & (far <= h)).mean())) for h in (10, 20, 60)]
    out["year"] = {}
    for y in range(eras[0][0], eras[-1][1] + 1):
        i = new[R.year[new] == y]
        out["year"][y] = [result(x, end) for x in (i, i[p[i] >= 80])]
        out["year"][y] = [[x["n"], x["r"][2], x["k"][2], x["m"][2], x["back"][1]] for x in out["year"][y]]
    return out


# ── 4. 1~5위를 사고팔아 보기 ───────────────────────────────────────────
@nb.njit(cache=True)
def trade(start, code, up, dn, O, H, L, C, V, listed, t0, t1, n, cost, hold):
    """어제 종가의 순위로 정해 오늘 시가에 산다. 원래 주가(up)에 닿으면 그 값에 팔고, 종가가 무너지는 선(dn) 아래로 내려가거나 hold일이 지나면 다음 날 시가에 판다. up·dn: 어제 종가의 몇 배"""
    cash, old = 1., 1.
    pos, day, gone = np.full(n, -1), np.zeros(n, np.int64), np.zeros(n, np.int64)
    share, paid, last, goal, stop, nav = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(t1 - t0)
    log = []
    for t in range(t0, t1):
        for s in range(n):
            j = pos[s]
            if j < 0 or not (last[s] < stop[s] or t - day[s] >= hold):
                continue
            o = O[t, j]
            if o > 0 and V[t, j] > 0:
                if H[t, j] <= L[t, j] and o / last[s] - 1 < -.14:
                    continue  # 하한가로 잠겨 못 판다
            elif gone[s] >= 9 and not listed[t, j]:
                o = last[s]  # 상장폐지: 마지막 가격에 정리한다
            else:
                continue  # 거래정지
            cash += share[s] * o * (1 - cost / 2)
            log.append((j, day[s], t, o / paid[s] - 1, 2. if last[s] < stop[s] else 0.))
            pos[s] = -1
        for k in range(start[t - 1], min(start[t], start[t - 1] + n)):
            free, j, o = np.nonzero(pos < 0)[0], code[k], O[t, code[k]]
            if not len(free):
                break
            if np.any(pos == j) or not (o > 0 and V[t, j] > 0) or o / C[t - 1, j] - 1 >= (.145 if H[t, j] <= L[t, j] else .295):
                continue  # 이미 담았거나, 거래가 없거나, 상한가로 시작해 살 수 없다
            s, pay = free[0], min(cash, old / n)
            if pay <= 1e-9:
                break
            pos[s], paid[s], share[s], day[s], last[s], gone[s] = j, o, pay * (1 - cost / 2) / o, t, o, 0
            goal[s], stop[s] = C[t - 1, j] * up[k], C[t - 1, j] * dn[k]
            cash -= pay
        v = cash
        for s in range(n):
            j = pos[s]
            if j < 0:
                continue
            if H[t, j] >= goal[s] and V[t, j] > 0:
                o = max(goal[s], O[t, j])
                cash += share[s] * o * (1 - cost / 2)
                v += share[s] * o * (1 - cost / 2)
                log.append((j, day[s], t, o / paid[s] - 1, 1.))
                pos[s] = -1
                continue
            if C[t, j] > 0:
                last[s] = C[t, j]
            gone[s] = 0 if listed[t, j] else gone[s] + 1
            v += share[s] * last[s]
        nav[t - t0] = old = v
    return nav, log


def job(a):
    """kind main 그대로, some 대상 종목을 무작위로 4분의 3만 남김, blind 점수를 보지 않고 후보 가운데 무작위로 고름"""
    kind, span, key, seed = a
    R, rg, key = rows(), np.random.default_rng(seed), {"n": SLOTS, "cost": COST, "hold": HOLD, "stop": BAND, **key}
    i = np.nonzero(hits()[0] & R.span(*span))[0]
    if kind == "some":
        i = i[(rg.random(len(R.codes)) < .75)[R.c[i]]]
    i = i[np.lexsort((-(get("v")[i] if kind != "blind" else rg.random(len(i))), R.d[i]))]
    start = np.searchsorted(R.d[i], np.arange(len(R.days) + 2))
    if "V" not in F.kept:
        F.kept["V"], F.kept["listed"] = np.nan_to_num(get("Volume", True)).astype(np.float32), get("Close", True) > 0
    t0, t1 = R.at(f"{span[0]}-01-01"), R.at(f"{span[1]}-12-32")
    nav, log = trade(start, R.c[i].astype(np.int64), 1 / (1 + R.f("h750")[i].astype(float)), R.f("line")[i].astype(float) * (1 - key["stop"]), *(get(k) for k in ("aO", "aH", "aL", "aC")), F.kept["V"], F.kept["listed"], t0, t1, key["n"], key["cost"], key["hold"])
    line = [np.r_[1., nav], *(R.idx[k, t0 - 1:t1] for k in (1, 3))]
    year = [float(100 * ((x[-1] / x[0]) ** (250 / len(nav)) - 1)) for x in line]
    if kind != "main":
        return year[0]
    when = np.array([int(x[:4]) for x in R.days[t0:t1]])
    years = {int(y): [one(100 * (x[q[-1] + 1] / x[q[0]] - 1)) for x in line] for y in np.unique(when) for q in [np.nonzero(when == y)[0]]}
    return {**dict(zip(("year", "kospi", "kosdaq"), year)), "dd": float(100 * (line[0] / np.maximum.accumulate(line[0]) - 1).min()), "years": years, "log": log, "net": np.array([100 * ((1 + x[3]) * (1 - key["cost"] / 2) ** 2 - 1) for x in log])}


TESTS = {"base": {}, "n10": {"n": 10}, "n20": {"n": 20}, "cost1": {"cost": .01}, "stop15": {"stop": .15}, "h120": {"hold": 120}, "h500": {"hold": 500}}


def plays(pool, spans):
    R, got = rows(), {}
    todo = [("main", s, v, 0) for s in spans for v in TESTS.values()] + [(k, s, {"n": n}, i) for k in ("some", "blind") for s in spans for n in (5, 10) for i in range(24)]
    for a, x in zip(todo, pool.imap(job, todo, 2)):
        got.setdefault((a[0], a[1], str(a[2])), []).append(x)
    out = []
    for span in spans:
        V = {k: got["main", span, str(v)][0] for k, v in TESTS.items()}
        b = V["base"]
        net, o, why = b["net"], np.argsort(b["net"])[::-1], np.array([x[4] for x in b["log"]])
        line = lambda i: [str(R.names[int(b["log"][i][0])]), *(str(R.days[int(x)]) for x in b["log"][i][1:3]), one(net[i])]
        total = np.log1p(b["year"] / 100) * len(b["years"])
        less = lambda k: one(100 * (np.exp((total - np.log1p(net[o[:k]] / 100 / SLOTS).sum()) / len(b["years"])) - 1))  # 가장 많이 번 k건을 빼면
        out.append({"span": list(span), **{k: one(b[k]) for k in ("year", "kospi", "kosdaq", "dd")}, "years": b["years"], "without": [less(1), less(3)], "tests": {k: [one(v["year"]), one(v["dd"])] for k, v in V.items()},
                    "trade": {"n": len(net), "win": one(100 * (net > 0).mean()), "avg": one(net.mean()), "days": one(np.mean([x[2] - x[1] for x in b["log"]])), "why": [one(100 * (why == k).mean()) for k in (1, 2, 0)], "best": [line(i) for i in o[:3]], "worst": [line(i) for i in o[::-1][:3]]},
                    **{k: [[one(q) for q in (np.mean(x), min(x), max(x), 100 * np.mean(np.array(x) > b["kospi"]))] for n in (5, 10) for x in [got[k, span, str({"n": n})]]] for k in ("some", "blind")}})
    return out


def report(pool, rule):
    R, hit, p = rows(), hits()[0], get("p")
    out = {"made": str(pd.Timestamp.today().date()), **tables(pool, ERAS), **dict(zip(("old", "new"), plays(pool, (OLD, NEW))))}
    # 올해 목록에 오른 종목: 사이트가 이어서 수익률을 잰다 [종목, 이름, 날, 점수, 원래 주가와 무너지는 선이 그날 종가의 몇 배인지]. listed는 마지막으로 목록에 있던 날
    new, i = fresh(hit & R.span(LAST - 1, LAST)), np.nonzero(hit & (R.d >= len(R.days) - FRESH - 1))[0]
    out["past"] = [[str(R.codes[R.c[j]]), str(R.names[R.c[j]]), str(R.days[R.d[j]]), one(p[j]), *(float(f"{x:.7g}") for x in (1 / (1 + float(R.f("h750")[j])), float(R.f("line")[j]) * (1 - BAND)))] for j in new[R.year[new] == LAST]]
    out["listed"] = {str(R.codes[R.c[j]]): str(R.days[R.d[j]]) for j in i}
    # 하루에 몇 종목이 목록에 있었나, 한 종목도 없던 날의 비율
    day = np.bincount(R.d[hit], minlength=len(R.days))
    when, seen = np.array([int(x[:4]) for x in R.days]), np.diff(R.start) > 0
    out["daily"] = {y: one(day[(when == y) & seen].mean()) for y in range(OLD[0], LAST + 1)}
    out["none"] = {y: round(100 * float((day[(when == y) & seen] == 0).mean())) for y in range(OLD[0], LAST + 1)}
    with open(os.path.join(HERE, "low.json"), "w", encoding="utf-8") as f:
        json.dump({**out, "rule": rule}, f, ensure_ascii=False, separators=(",", ":"))
    return out


def same(rule, n=400):
    """사이트의 계산(low.py)이 여기서 쓴 계산과 같은지"""
    sys.path.insert(0, os.path.dirname(HERE))
    import low
    assert all(getattr(low, k) == globals()[k] for k in "FALL BAND SLIP LONG MOST FRESH NEAR UP DOWN AFTER".split())
    R, g, f, score, far, rg = rows(), {k: get(k, True) for k in (*F.RAW, "bad")}, rows().f, get("score"), 0, np.random.default_rng(0)
    (hit, wait), al = hits(), R.span(OLD[0], LAST)
    for m, want in ((hit, 1), (wait, 2), (~hit & ~wait & (f("h750") <= -FALL), 0), (~hit & ~wait, 0)):
        for i in rg.choice(np.nonzero(m & al)[0], n, False):
            s = F.tape(R.c[i], g)
            C = s["C"][:np.searchsorted(s["D"], R.d[i]) + 1].tolist()
            ago, top = 0, 0
            for k, x in enumerate(C[::-1][:750]):
                if x > top * UP:
                    top, ago = x, k
            step, near, past, line, days = low.stage(C, ago, top / C[-1])
            got = 1 if step == 3 else 2 if near else 0
            if got != want or want and (ago != f("peak")[i] or abs(line - f("line")[i]) > 1e-6 or days != f("base")[i] or want == 1 and past != f("ago")[i]):
                raise SystemExit(f"사이트의 계산과 다릅니다: {R.codes[R.c[i]]} {R.days[R.d[i]]} {step, near, past, line, days} {want}")
            if want and np.isfinite(score[i]):
                s = score[R.start[R.d[i]]:R.start[R.d[i] + 1]]
                v, _ = low.points({k: float(get(f"q_{k}", True)[i]) for t in THEMES.values() for k in t if k not in ("over", "base", "peak")} | low.gauge(line, days, ago), float(score[i]) / float(np.sqrt(np.nanmean(s.astype(float) ** 2))), rule)
                far = max(far, abs(v - get("v")[i]), abs(low.grade(v, rule) - get("p")[i]) / 100)
    print(f"사이트 계산과 견줌: 모습 {4 * n}건이 모두 같고, 점수의 가장 큰 차이 {far:.1e}", flush=True)


def seed():
    """사이트 시세보다 앞선 자료 → low_seed.json.gz. 지금 상장된 보통주마다
    rows: 마지막 날에서 거꾸로 볼 때 차례로 더 높아지는 3년 동안의 종가 [며칠 전, 마지막 종가의 몇 배, …]
    when, path: 첫날보다 앞선 3년 치 종가를 닷새에 한 값으로 줄인 것 (닷새의 첫날, 마지막 종가의 몇 배). 그래프에만 쓴다
    old: 사이트 시세의 첫날(from) 바로 앞 OLDER거래일의 종가 (from부터의 첫 종가의 몇 배). 횡보 구간과 240일선을 거슬러 보는 데 쓴다"""
    sys.path.insert(0, os.path.dirname(HERE))
    import low
    R, g, out, old, path = rows(), {k: get(k, True) for k in (*F.RAW, "bad")}, {}, {}, {}
    with gzip.open(os.path.join(HERE, "flow_seed.json.gz"), "rt", encoding="utf-8") as f:
        now = json.load(f)
    keep, day0 = set(now["rows"]), int(np.searchsorted(R.days, now["days"][0]))
    cuts = list(range(day0, len(R.days) - low.YEARS3 - low.PACK, -low.PACK))[::-1]
    for j, c in enumerate(R.codes):
        s = F.tape(j, g) if c in keep else None
        if s:
            v, top, near = s["C"][::-1][:750], 0, len(s["D"]) - np.searchsorted(s["D"], len(R.days) - 100)
            out[c] = []
            for k, x in enumerate(v):
                if x > top:
                    top = x
                    if k >= near:  # 최근 100거래일은 사이트 시세로 늘 알 수 있다 (low.RECENT)
                        out[c] += [k, float(f"{x / v[0]:.7g}")]
            path[c] = [x and float(f"{x / v[0]:.4g}") for x in low.thin(s["D"].tolist(), s["C"].tolist(), cuts)]
            e = np.searchsorted(s["D"], day0)
            if 0 < e < len(s["D"]):
                old[c] = [float(f"{x / s['C'][e]:.5g}") for x in s["C"][max(0, e - OLDER):e]]
    with open(os.path.join(HERE, "low_seed.json.gz"), "wb") as f, gzip.GzipFile("", "wb", 9, f, mtime=0) as z:
        z.write(json.dumps({"d": str(R.days[-1]), "from": now["days"][0], "rows": out, "when": [str(R.days[k]) for k in cuts[:-1]], "path": path, "old": old}, separators=(",", ":")).encode())


def prepare(folder, work, say):
    F.prepare(folder, work, say)
    if not F.done(f"s_{LATER[-1]}") or not F.done(f"f_{SHAPE[-1]}"):
        with F.Pool(4) as pool:
            shapes(pool)
        F.kept.clear()
        say("모습과 결과")
        mates()
        say("비슷한 종목의 평균")


def main(folder, work, fill=False):
    t0 = time.time()
    say = lambda x: print(f"{time.time() - t0:5.0f}초 {x}", flush=True)
    prepare(folder, work, say)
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
