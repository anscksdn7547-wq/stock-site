#!/usr/bin/env python3
"""저점돌파 찾기의 조건·점수 만들기와 검증 (코스피·코스닥의 모든 보통주). 결과: low.json (--seed: low_seed.json.gz)

준비: pip install numpy pandas pyarrow numba lightgbm
실행: python3 research/low_study.py <자료 폴더> <작업 폴더> [--seed]   (폴더는 flow_study.py와 같은 것을 쓴다. 그쪽 단계가 끝나 있으면 코어 4개로 약 1분)

찾는 모습: 주가가 높았던 종목이 크게 떨어져 낮은 자리에서 오래 횡보하다가, 아직 바닥에 가까울 때 60일 평균선을 아래에서 위로 넘은 것
1. 떨어짐: 신호가 난 날과 오늘의 종가가 3년(750거래일) 최고 종가보다 30% 넘게 아래
2. 횡보: 신호가 나기 전날까지 종가가 가장 높은 종가에서 25% 아래까지의 띠 안에 120거래일 넘게 머묾. 띠 아래로 벗어난 날은 열에 하나까지 봐준다(zone)
3. 신호: 종가가 60일 평균선을 넘음. 넘기 전 20거래일 가운데 선 위에 있던 날은 10일까지다. 넘은 날의 종가는 횡보 구간 안이고, 그 구간의 바닥(가장 낮은 종가)보다 30% 안쪽이다
4. 후보: 신호가 난 지 20거래일 안이고, 그동안 계속 60일선 위이고, 신호가 난 날보다 10% 넘게 오르지 않았고, 지금도 바닥에서 30% 안쪽
   기다리는 종목: 1과 2의 모습이고 바닥에서 30% 안쪽이면서, 60일선 아래 3% 안까지 온 것
대상은 세력찾기와 같다(시가총액 300억 원, 20일 평균 거래대금 3억 원 이상, 관리·환기종목과 스팩 제외).

점수: 세력찾기 점수(flow_study.py가 두 해마다 그 전 자료로만 새로 배운 것)를 그날 점수들의 흩어진 정도로 나눈다.
  화면의 0~100은 2007~2020년에 후보이던 줄 가운데 아래에서 몇 %인지다. 50점이 안 되는 종목은 목록에서 뺀다.

왜 바꿨나: 앞 방식은 종가가 횡보 구간의 가장 높은 종가를 넘은 뒤에 잡아서, 그 구간의 바닥보다 이미 46~53% 올라 있었다(가운데 값). 지금 방식은 15~18% 위에서 잡는다.

검증: 조건과 점수는 2003~2020년만 보고 정한 뒤에 2021~2026년을 한 번 열었다. 다만 앞선 방식들을 시험하며 이 기간을 본 적이 있다.
- 2020년까지: 낮은 자리라는 것만으로는 나은 것이 없었다. 바닥에서 5% 안쪽은 오히려 비슷한 종목보다 못했다.
  5일선이 20일선을 넘음, 종가가 20·40·60·80·120일선을 넘음, 20일 최고 종가를 넘음은 서로 비슷했고, 어느 것이나 세력찾기 점수가 높은 쪽만 비슷한 종목보다 나았다. 두 기간(2007~2013, 2014~2020)에서 가장 고른 것이 60일선이었다.
  낮은 자리만으로 새로 배운 점수나, 조용한 정도·떨어진 정도를 더한 점수는 나아지지 않아 쓰지 않았다.
  바닥에서의 거리(20~35%), 횡보 기간(60~180거래일), 떨어진 정도(20~50%), 신호 뒤의 날수와 오름을 바꿔도 같은 쪽이다.
- 2021~2026년: 비슷한 종목보다는 조금 나았지만(반년 뒤 2021년 +0.6%p, 2022년부터 +1.5%p) 2022년부터는 코스피에 크게 뒤졌다(-1.3%, 13.3%).
  앞 방식과 견주면 무너졌을 때의 손실이 절반(-19%, -37%)인 대신 더 자주 무너졌고(열에 일곱여덟), 2021년까지의 평균 수익률은 낮고 2022년부터는 높다.
  1~5위를 굴린 결과는 한 해 14.4%로 코스피(10.8%)보다 높지만 열 종목으로 나누면 -0.4%여서 운이 크다. 그래서 사고파는 목록이 아니라 지켜볼 목록으로 보여준다.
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
FALL, BAND, SLIP, LONG, MOST = .30, .25, .10, 120, 250  # 떨어진 정도, 횡보하는 띠의 폭, 띠를 벗어나도 되는 날, 횡보로 보는 가장 짧은 기간과 세는 한도
LINE, BACK, UNDER = 60, 20, 10  # 신호로 보는 평균선, 그 선을 넘기 전에 살피는 날수와 그 가운데 선 위에 있어도 되는 날
DEEP, RUN, FRESH, NEAR, FLOOR, CUT = .30, .10, 20, .03, .03, 50  # 바닥에서 떨어져도 되는 정도, 신호가 난 뒤 올라도 되는 정도, 후보로 두는 날수, 기다리는 종목의 거리, 바닥에서 이만큼 더 내려가면 무너진 것, 목록에 올리는 가장 낮은 점수
UP, DOWN = 1 + 1e-6, 1 - 1e-6  # 이어 붙인 가격의 소수점 오차를 넘어설 때만 높다, 낮다고 본다
OLDER = 120  # 사이트 시세의 첫날 앞으로 더 이어 줄 종가의 날수
# 3년 최고 종가 대비, 그것이 며칠 전인지, 1 신호가 난 종목 2 기다리는 종목, 신호가 난 지 며칠, 오늘 종가의 몇 배인지(60일선, 횡보 구간의 가장 높은 종가, 가장 낮은 종가), 횡보한 날수, 신호가 난 날보다 오른 정도,
# 신호와 상관없이 오늘까지 횡보한 종목이라면 바닥보다 얼마나 위인지, 견줄 옛 기준(횡보 구간의 가장 높은 종가를 처음 넘은 지 20거래일 안)이면 그 구간의 바닥보다 얼마나 위인지,
# 60일선 대신 다른 신호를 썼다면 후보인지(5일선이 20일선을 넘음, 종가가 20일선을 넘음, 120일선을 넘음)
SHAPE = "h750 peak hit ago line top low base gain spot over x5 x20 x120".split()
LATER = "r60 r120 r250 hit250 hit500".split()  # 그 뒤의 등락률, 1년·2년 안에 3년 최고 종가에 닿았는지
DEPTH = [-.7, -.6, -.5, -.45, -.4, -.35, -.3, -.2]
BANDS = ((80, 101), (50, 80), (20, 50), (-1, 20))
HIGHS = ((-1, 5), (5, 10), (10, 15), (15, 20), (20, 30), (30, 99))  # 바닥보다 몇 % 위인지
ERAS = (OLD, (NEW[0], NEW[0]), (NEW[0] + 1, LAST))  # 2021년은 결과가 유난히 좋아 그 뒤와 따로 본다
AFTER = (20, 60, 120, 250)


# ── 1. 모습과 그 뒤의 결과 ────────────────────────────────────────────
@nb.njit(cache=True)
def zone(C, e):
    """e번째 날에서 거꾸로 센 횡보 구간 [날수, 그동안의 가장 높은 종가, 가장 낮은 종가]. 가장 높은 종가에서 25% 아래까지를 띠로 보고, 띠 아래로 벗어난 날이 10%까지인 가장 긴 기간을 고른다"""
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
    return best, line, C[e - best + 1:e + 1].min() if best else 0.


@nb.njit(cache=True)
def means(C, n):
    """n일 평균선. 날이 모자라면 아주 큰 값(늘 선 아래로 본다)"""
    out, s = np.full(len(C), np.inf), 0.
    for i in range(len(C)):
        s += C[i] - (C[i - n] if i >= n else 0.)
        if i >= n - 1:
            out[i] = C[i - n + 1:i + 1].mean()
    return out


@nb.njit(cache=True)
def crossed(C, above, i, k, old):
    """i번째 날에 신호가 나 있는 종목이라면 [신호가 난 날, 횡보한 날수, 그 구간의 가장 높은 종가, 가장 낮은 종가], 아니면 날이 -1. above: 날마다 종가가 평균선 위인지, k·old: 3년 최고 종가의 자리와 값"""
    j = i
    while j > 0 and above[j - 1] and i - j <= FRESH:
        j -= 1
    if above[i] and i - j <= FRESH and j >= LINE + BACK and above[j - BACK:j].sum() <= UNDER and j > k and max(C[i], C[j]) <= old * (1 - FALL) * UP and C[i] <= C[j] * (1 + RUN) * UP:
        b, t, low = zone(C, j - 1)
        if b >= LONG and C[j] <= t * UP and max(C[i], C[j]) <= low * (1 + DEEP) * UP:
            return j, b, t, low
    return -1, 0, 0., 0.


@nb.njit(cache=True)
def jump(C, i, old):
    """옛 기준의 후보라면 [돌파한 지 며칠, 그 구간의 가장 낮은 종가], 아니면 -1. 견주는 데만 쓴다"""
    hit = np.zeros(2 * FRESH + 1, np.bool_)
    for e in range(2 * FRESH + 1):
        j = i - e
        if j >= LONG and C[j] > C[j - LONG:j].max() * UP:
            b, t, _ = zone(C, j - 1)
            hit[e] = b >= LONG and C[j] > t * UP
    for e in range(FRESH + 1):
        if hit[e] and not hit[e + 1:e + FRESH + 1].any():
            b, t, low = zone(C, i - e - 1)
            return (e, low) if C[i - e] <= old * (1 - FALL) * UP and C[i] >= t * DOWN else (-1, 0.)
    return -1, 0.


@nb.njit(cache=True)
def shape(D, O, H, C, at, ndays, nx, ny):
    """거래가 있던 날만 이은 한 종목에서, at번째 거래일마다 [모습 SHAPE], [결과 LATER]"""
    n, M, m20 = len(C), means(C, LINE), means(C, 20)
    X, Y, above = np.full((len(at), nx), np.nan, np.float32), np.full((len(at), ny), np.nan, np.float32), C > M * UP
    others = (means(C, 5) > m20 * UP, C > m20 * UP, C > means(C, 120) * UP)
    for q, i in enumerate(at):
        x, y, old, k = X[q], Y[q], C[i], i
        for j in range(i - 1, max(-1, i - 750), -1):
            if C[j] > old * UP:
                old, k = C[j], j
        x[0], x[1], x[2] = C[i] / old - 1, i - k, 0
        if C[i] <= old * (1 - FALL) * UP:
            b, t, low = zone(C, i)
            if b >= LONG:
                x[9] = 100 * (C[i] / low - 1)
                if not above[i] and C[i] >= M[i] * (1 - NEAR) * DOWN and i >= LINE + BACK and above[i - BACK + 1:i + 1].sum() <= UNDER and C[i] <= low * (1 + DEEP) * UP:
                    x[2], x[4], x[5], x[6], x[7] = 2, M[i] / C[i], t / C[i], low / C[i], b
            e, low = jump(C, i, old)
            if e >= 0:
                x[10] = 100 * (C[i] / low - 1)
            j, b, t, low = crossed(C, above, i, k, old)
            if j >= 0:
                x[2], x[3], x[4], x[5], x[6], x[7], x[8] = 1, i - j, M[i] / C[i], t / C[i], low / C[i], b, C[i] / C[j] - 1
            for e in range(3):
                x[11 + e] = crossed(C, others[e], i, k, old)[0] >= 0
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
    """[신호가 난 종목, 기다리는 종목]. 사이트의 목록(listed)은 이 가운데 점수가 CUT 이상인 것이다"""
    return rows().f("hit") == 1, rows().f("hit") == 2


def listed():
    return hits()[0] & (get("p") >= CUT)


def mark():
    """점수: 세력찾기 점수(flow_study.py가 두 해마다 그 전 자료로만 새로 배운 것)를 그날 살핀 종목의 표준편차가 1이 되게 맞춘 것.
    화면의 0~100은 2007~2020년에 신호가 나 있던 줄 가운데 아래에서 몇 %인지다. 그 눈금을 돌려준다"""
    R, n, s = rows(), len(rows().days), get("score").astype(float)
    sd = np.sqrt(np.bincount(R.d, np.nan_to_num(s) ** 2, n) / np.maximum(np.bincount(R.d, np.isfinite(s), n), 1))
    v = s / np.maximum(sd, 1e-9)[R.d]
    old = np.sort(v[hits()[0] & R.span(*OLD) & np.isfinite(v)])
    put("v", v)
    put("p", np.where(np.isfinite(v), 100 * np.searchsorted(old, v) / len(old), -1).astype(np.float32))
    return {"cost": COST, "themes": list(F.THEMES), "grades": [round(float(x), 4) for x in np.quantile(old, np.linspace(0, 1, 201))]}


# ── 3. 그 뒤 어떻게 됐나 ──────────────────────────────────────────────
@nb.njit(cache=True)
def walk(D, O, H, C, i, old, top, stop, most):
    """다음 날 시가에 산 뒤 [1 원래 주가에 닿음 / 2 종가가 stop 아래로 무너짐 / 0 most거래일 동안 둘 다 아님, 걸린 날수, 수익률, 그 안에 종가가 횡보 구간의 가장 높은 종가를 넘었는지]. 무너지면 그다음 날 시가에 판다"""
    n, p, over = len(C), O[i + 1], 0.
    for j in range(i + 1, n):
        if H[j] >= old * DOWN:
            return 1., D[j] - D[i], max(old, O[j]) / p - 1, 1.
        if C[j] < stop * DOWN:
            return 2., D[j] - D[i], (O[j + 1] if j + 1 < n else C[j]) / p - 1, over
        if C[j] > top * UP:
            over = 1.
        if D[j] - D[i] >= most:
            break
    return 0., min(D[j] - D[i], most), C[j] / p - 1, over


def goes(a):
    """a: 줄 번호들. 원래 주가, 횡보 구간의 가장 높은 종가, 무너지는 선(가장 낮은 종가의 3% 아래)까지의 결과. was: 견줄 옛 기준의 후보 (그 구간의 바닥을 쓴다)"""
    i, most, was = a
    R, g, out = rows(), {k: get(k, True) for k in (*F.RAW, "bad")}, np.zeros((len(i), 4), np.float32)
    old, top = 1 / (1 + R.f("h750")[i].astype(float)), R.f("top")[i].astype(float)
    low = 1 / (1 + R.f("over")[i].astype(float) / 100) if was else R.f("low")[i].astype(float)
    for c in np.unique(R.c[i]):
        s = F.tape(int(c), g)
        for e in np.nonzero(R.c[i] == c)[0]:
            j = int(np.searchsorted(s["D"], R.d[i[e]]))
            out[e] = walk(s["D"], s["O"], s["H"], s["C"], j, s["C"][j] * old[e], s["C"][j] * top[e], s["C"][j] * low[e] * (1 - FLOOR), most)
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
    end 2년이 지난 것만: [원래 주가에 먼저 닿은 비율, 바닥 아래로 먼저 무너진 비율, 둘 다 아닌 비율, 그렇게 팔았을 때의 평균 수익률, 평균 날수, 건수, 무너지기 전에 횡보 구간의 가장 높은 종가를 넘은 비율, 닿은 것과 무너진 것의 평균 수익률]"""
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
    out["end"] = [*(one(100 * (e[:, 0] == k).mean()) for k in (1, 2, 0)), one(net(e[:, 2]).mean()), one(e[:, 1].mean()), len(e), one(100 * e[:, 3].mean()), *(one(net(e[e[:, 0] == k, 2]).mean()) if (e[:, 0] == k).any() else None for k in (1, 2))] if len(e) else None
    return out


def ends(pool, new, was=False):
    """새 후보마다 walk의 결과 (줄 번호로 찾는 표)"""
    R, out = rows(), np.full((len(rows().d), 4), np.nan, np.float32)
    o = new[np.argsort(R.c[new], kind="stable")]
    todo = np.array_split(o, 32)
    for i, x in zip(todo, pool.map(goes, [(i, 500, was) for i in todo], 1)):
        out[i] = x
    return out


def tables(pool, eras):
    R, (hit, wait), p, f = rows(), hits(), get("p"), rows().f
    al, good = (fresh(m & R.span(eras[0][0], eras[-1][1])) for m in (hit, listed()))  # 신호가 난 모두, 그 가운데 목록에 오른 것
    bad = fresh(hit & ~listed() & R.span(eras[0][0], eras[-1][1]))
    end = ends(pool, np.unique(np.concatenate((al, good, bad))))
    now = lambda i, s: i[R.span(*s)[i]]
    cut = lambda i, v, bands: [result(i[(v[i] >= a) & (v[i] < b)], end) for a, b in bands]
    less = lambda i: {k: v for k, v in result(i, end * np.nan).items() if k != "end"}
    mid = lambda i, v: one(np.median(v[i])) if len(i) else None
    four = lambda s: [*cut(now(good, s), p, BANDS[:2]), *cut(now(bad, s), p, BANDS[2:])]
    fall, high, over = -100 * f("h750"), 100 * (1 / f("low") - 1), fresh((f("over") >= 0) & (p >= CUT))
    past = ends(pool, over, True)
    out = {"eras": [{"span": list(s), "all": result(now(good, s), end), "bands": four(s), "high": mid(now(good, s), high)} for s in eras], "bands": four((eras[0][0], eras[-1][1])),
           "depth": cut(good, fall, ((30, 40), (40, 50), (50, 60), (60, 101))),
           # 신호를 보지 않고 낮은 자리에 있는 것만으로 고르면 (바닥보다 얼마나 위인지로 나눔)
           "spot": [[less(x[(v := f("spot")[x]) >= a][v[v >= a] < b]) for a, b in HIGHS] for s in eras for x in [fresh((f("spot") >= 0) & R.span(*s))]],
           # 옛 기준: 횡보 구간의 가장 높은 종가를 처음 넘은 종목 (같은 점수로 거른 것). high는 바닥보다 얼마나 위였는지의 가운데 값
           "over": [result(now(over, s), past) | {"high": mid(now(over, s), f("over"))} for s in eras],
           # 60일선 대신 다른 선을 넘은 것을 신호로 썼다면
           "lines": {k: [less(x) for s in eras for x in [fresh((f(k) == 1) & (p >= CUT) & R.span(*s))]] for k in ("x5", "x20", "x120")},
           "wait": [less(x) for s in eras for x in [fresh(wait & (p >= CUT) & R.span(*s))]]}
    # 목록에 오른 날 코스피가 1년 고점에서 얼마나 내려와 있었는지
    k = pd.Series(R.idx[1])
    drop = -100 * (k / k.rolling(250, min_periods=1).max() - 1).values[R.d]
    out["mood"] = cut(good, drop, ((-1, 10), (10, 20), (20, 101)))
    # 기다리는 종목이 5·10·20거래일 안에 목록에 오른 비율
    at, i = np.sort((R.c.astype(np.int64) * 10000 + R.d)[listed()]), fresh(wait & (p >= CUT) & R.span(eras[0][0], eras[-1][1]))
    me = R.c[i].astype(np.int64) * 10000 + R.d[i]
    far = at[np.minimum(np.searchsorted(at, me + 1), len(at) - 1)] - me
    out["cross"] = [round(float(100 * ((far > 0) & (far <= h)).mean())) for h in (5, 10, 20)]
    out["year"] = {}
    for y in range(eras[0][0], eras[-1][1] + 1):
        i = good[R.year[good] == y]
        out["year"][y] = [[x["n"], x["r"][2], x["k"][2], x["m"][2], x["back"][1]] for x in (result(x, end) for x in (i, i[p[i] >= 80]))]
    return out


# ── 4. 1~5위를 사고팔아 보기 ───────────────────────────────────────────
@nb.njit(cache=True)
def trade(start, code, up, dn, O, H, L, C, V, listed, t0, t1, n, cost, hold):
    """어제 종가의 순위로 정해 오늘 시가에 산다. 목표(up: 원래 주가)에 닿으면 그 값에 팔고, 종가가 무너지는 선(dn) 아래로 내려가거나 hold일이 지나면 다음 날 시가에 판다. up·dn: 어제 종가의 몇 배"""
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
    R, rg, key = rows(), np.random.default_rng(seed), {"n": SLOTS, "cost": COST, "hold": HOLD, "stop": FLOOR, "goal": "h750", **key}
    i = np.nonzero(listed() & R.span(*span))[0]
    if kind == "some":
        i = i[(rg.random(len(R.codes)) < .75)[R.c[i]]]
    i = i[np.lexsort((-(get("v")[i] if kind != "blind" else rg.random(len(i))), R.d[i]))]
    start = np.searchsorted(R.d[i], np.arange(len(R.days) + 2))
    if "V" not in F.kept:
        F.kept["V"], F.kept["listed"] = np.nan_to_num(get("Volume", True)).astype(np.float32), get("Close", True) > 0
    t0, t1 = R.at(f"{span[0]}-01-01"), R.at(f"{span[1]}-12-32")
    nav, log = trade(start, R.c[i].astype(np.int64), R.f("top")[i].astype(float) if key["goal"] == "top" else 1 / (1 + R.f("h750")[i].astype(float)), R.f("low")[i].astype(float) * (1 - key["stop"]), *(get(k) for k in ("aO", "aH", "aL", "aC")), F.kept["V"], F.kept["listed"], t0, t1, key["n"], key["cost"], key["hold"])
    line = [np.r_[1., nav], *(R.idx[k, t0 - 1:t1] for k in (1, 3))]
    year = [float(100 * ((x[-1] / x[0]) ** (250 / len(nav)) - 1)) for x in line]
    if kind != "main":
        return year[0]
    when = np.array([int(x[:4]) for x in R.days[t0:t1]])
    years = {int(y): [one(100 * (x[q[-1] + 1] / x[q[0]] - 1)) for x in line] for y in np.unique(when) for q in [np.nonzero(when == y)[0]]}
    return {**dict(zip(("year", "kospi", "kosdaq"), year)), "dd": float(100 * (line[0] / np.maximum.accumulate(line[0]) - 1).min()), "years": years, "log": log, "net": np.array([100 * ((1 + x[3]) * (1 - key["cost"] / 2) ** 2 - 1) for x in log])}


TESTS = {"base": {}, "n10": {"n": 10}, "n20": {"n": 20}, "cost1": {"cost": .01}, "stop10": {"stop": .10}, "top": {"goal": "top"}, "h120": {"hold": 120}, "h500": {"hold": 500}}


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
    R, hit, p = rows(), listed(), get("p")
    out = {"made": str(pd.Timestamp.today().date()), **tables(pool, ERAS), **dict(zip(("old", "new"), plays(pool, (OLD, NEW))))}
    # 올해 목록에 오른 종목: 사이트가 이어서 수익률을 잰다 [종목, 이름, 날, 점수, 원래 주가, 횡보 구간의 가장 높은 종가, 무너지는 선이 그날 종가의 몇 배인지]. listed는 마지막으로 목록에 있던 날
    new, i = fresh(hit & R.span(LAST - 1, LAST)), np.nonzero(hit & (R.d >= len(R.days) - FRESH - 1))[0]
    out["past"] = [[str(R.codes[R.c[j]]), str(R.names[R.c[j]]), str(R.days[R.d[j]]), one(p[j]), *(float(f"{x:.7g}") for x in (1 / (1 + float(R.f("h750")[j])), float(R.f("top")[j]), float(R.f("low")[j]) * (1 - FLOOR)))] for j in new[R.year[new] == LAST]]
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
    assert all(getattr(low, k) == globals()[k] for k in "FALL BAND SLIP LONG MOST LINE BACK UNDER DEEP RUN FRESH NEAR FLOOR CUT UP DOWN AFTER".split())
    R, g, f, score, far, rg = rows(), {k: get(k, True) for k in (*F.RAW, "bad")}, rows().f, get("score"), 0, np.random.default_rng(0)
    (hit, wait), al = hits(), R.span(OLD[0], LAST)
    for m, want in ((hit, 1), (wait, 2), (~hit & ~wait & (f("spot") >= 0), 0), (~hit & ~wait & (f("h750") <= -FALL), 0), (~hit & ~wait, 0)):
        for i in rg.choice(np.nonzero(m & al)[0], n, False):
            s = F.tape(R.c[i], g)
            C = s["C"][:np.searchsorted(s["D"], R.d[i]) + 1].tolist()
            ago, top = 0, 0
            for k, x in enumerate(C[::-1][:750]):
                if x > top * UP:
                    top, ago = x, k
            x = low.stage(C, ago, top / C[-1])
            got = 1 if x["step"] == 3 else 2 if x["wait"] else 0
            if got != want or want and (ago != f("peak")[i] or x["days"] != f("base")[i] or max(abs(x[k] - f(k)[i]) for k in ("line", "top", "low")) > 1e-6 or want == 1 and x["ago"] != f("ago")[i]):
                raise SystemExit(f"사이트의 계산과 다릅니다: {R.codes[R.c[i]]} {R.days[R.d[i]]} {x} {want}")
            if want and np.isfinite(score[i]):
                s = score[R.start[R.d[i]]:R.start[R.d[i] + 1]]
                v = float(score[i]) / float(np.sqrt(np.nanmean(s.astype(float) ** 2)))
                far = max(far, abs(v - get("v")[i]), abs(low.grade(v, rule) - get("p")[i]) / 100)
    print(f"사이트 계산과 견줌: 모습 {5 * n}건이 모두 같고, 점수의 가장 큰 차이 {far:.1e}", flush=True)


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
    say("점수")
    with F.Pool(4) as pool:
        out = report(pool, rule)
    say("성적 " + json.dumps({k: [out[k][q] for q in ("year", "kospi", "kosdaq", "dd", "without", "some", "blind")] for k in ("old", "new")}))
    same(rule)
    if fill:
        seed()
        say("3년 최고 종가")


if __name__ == "__main__":
    main(*sys.argv[1:3], "--seed" in sys.argv)
