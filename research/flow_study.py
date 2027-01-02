#!/usr/bin/env python3
"""세력찾기 공식 만들기와 검증 (코스피·코스닥의 모든 보통주). 결과: flow_model.json, flow.json (--seed: flow_seed.json.gz)

준비: pip install numpy pandas pyarrow numba lightgbm
실행: python3 research/flow_study.py <자료 폴더> <작업 폴더> [--seed]   (코어 4개로 약 15분, 작업 폴더에 6GB. 끝낸 단계는 건너뛴다)
자료 폴더: daily.py와 같다. 2000년부터 LAST년까지의 mYYYY.parquet, ks11-YYYY.csv, kq11-YYYY.csv (상장폐지 종목 포함)

공식
1. 신호: 거래가 있던 날만 이어 붙여 거래량·거래대금·시가·고가·저가·종가로 104가지를 잰다 (NAMES, 주제는 THEMES).
   사이트는 같은 계산을 flow.measure로 한다. 두 계산이 같은지는 same()이 확인한다.
2. 순위: 그날 살핀 종목(시가총액 300억 원, 20일 평균 거래대금 3억 원 이상) 안에서의 순위 0~250으로 바꾼다.
3. 배운 점수: 이런 순위였던 종목을 다음 거래일 시가에 샀다면 10·20·40거래일 뒤에 얼마나 더 올랐는지를 결정 나무 묶음(LightGBM)이 배운다.
   그날 전체 평균과 견준 것(mix)과 크기·변동이 비슷한 종목과 견준 것(mixm) 둘을 표준화해 더한다. 묶음마다 씨앗 두 개를 평균한다.
4. 규칙: 시가총액 1,000억 원, 20일 평균 거래대금 10억 원 이상인 종목의 1~5위를 다음 거래일 시가에 사고, 100위 밖으로 밀리면 다음 거래일 시가에 판다.

검증
- 방법은 모두 2007~2020년으로 골랐다. 2021년부터의 결과는 1~4를 다 정한 뒤에 한 번만 열어 보았다.
- 두 해마다 그 전 자료로만 새로 배운다. 결과를 아는 데 40거래일이 걸리므로 맞힐 해의 62거래일 전 자료까지만 쓴다.
- 거래가 정지된 종목은 다시 거래될 때까지 돈이 묶인 채로 두고, 상한가로 시작하면 사지 못하고 하한가로 잠기면 팔지 못한 것으로 본다.
- 다섯 종목뿐이라 우연의 몫이 크다. 대상 종목을 무작위로 4분의 3만 남기고 24번 되풀이한 성적(part)도 함께 본다.
- 횡보하는 종목만 고르는 방법(quiet)도 2007~2020년으로 규칙과 합격 기준 두 가지를 먼저 정하고 시험했다. 한 해 평균이 코스피보다 5%p 넘게
  높을 것은 통과했지만, 다음 날 종가에 사고팔아도 코스피보다 높을 것은 통과하지 못해 사는 목록으로 쓰지 않는다.

새로 배우기: 두 해마다 1월에 자료를 더 받고 LAST를 지난해로 바꿔 실행한 뒤, 바뀐 flow_model.json과 flow.json을 올린다. 다음은 2029년 1월이다.
"""
import datetime as dt
import gzip
import json
import os
import sys
import time
from multiprocessing import get_context

import numba as nb
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LAST = 2026
OLD, NEW = (2007, 2020), (2021, LAST)  # 방법을 고른 기간, 다 정한 뒤에 열어 본 기간
CAP, AMOUNT, SLOTS, OUT, COST = 1e11, 1e9, 5, 100, .006
AIM = {10: (1.4, -.35, .7), 20: (1., -.5, 1.), 40: (.5, -.6, 1.5)}  # 내다보는 거래일: 비중, 가장 작은 값과 큰 값 (몇 종목의 큰 값에 끌려가지 않게 자른다)
RAW = ("Close", "Changes", "Open", "High", "Low", "Volume", "Amount", "Marcap")
NAMES = ("r1 r3 r5 r10 r20 r40 r60 r120 r250 box10 box20 box40 box60 cbox20 cbox60 pos20 pos60 pos250 hi60 hi250 lo250 vol20 vol60 vol120 volc atrc "
         "ma20 ma60 ma120 magap max20 max60 nlim250 nbig250 v1_20 v3_20 v5_20 v5_60 v10_60 v20_60 v20_120 v60_250 vm5_60 vm10_60 vm20_120 nv5 nv10 nv20 "
         "vsl10 vsl20 dry3 vcv20 lamt20 turn20 turn250 clv1 clv5 clv10 clv20 cmf5 cmf10 cmf20 cmf60 obv5 obv10 obv20 obv60 obv120 obvp60 obvd60 obvp120 "
         "obvd120 ud20 ud60 adp60 add60 vw1 vw5 vw20 vw60 vw120 avl60 avl120 avv60 avv120 avh120 avh250 dsv60 abs20 abs60 eff20 illc mjb20 mjb60 gjb20 "
         "lt5 lt20 ut5 ut20 up10 up20 on20 in20 lcap").split()
THEMES = {
    "거래량이 마르고 느는 흐름": "v1_20 v3_20 v5_20 v5_60 v10_60 v20_60 v20_120 v60_250 vm5_60 vm10_60 vm20_120 nv5 nv10 nv20 vsl10 vsl20 dry3 vcv20",
    "사고파는 힘 (OBV, CLV)": "clv1 clv5 clv10 clv20 cmf5 cmf10 cmf20 cmf60 obv5 obv10 obv20 obv60 obv120 obvp60 obvd60 obvp120 obvd120 ud20 ud60 adp60 "
                        "add60 lt5 lt20 ut5 ut20 up10 up20 on20 in20",
    "평균 매수 단가 (VWAP, AVWAP)": "vw1 vw5 vw20 vw60 vw120 avl60 avl120 avv60 avv120 avh120 avh250 dsv60",
    "매집과 급등의 흔적": "abs20 abs60 mjb20 mjb60 gjb20 nlim250 nbig250 max60",
    "1년 안에서의 위치": "r120 r250 pos250 hi60 hi250 lo250 ma120",
    "최근 석 달 주가": "r1 r3 r5 r10 r20 r40 r60 pos20 pos60 ma20 ma60 max20",
    "주가가 흔들리는 폭": "box10 box20 box40 box60 cbox20 cbox60 vol20 vol60 vol120 volc atrc magap eff20",
    "회사 크기와 손바뀜": "lamt20 turn20 turn250 lcap illc"}
AFTER = "buy r10 r20 r40 mfe10 mfe40 mae40 o1 c1".split()  # 그 뒤의 결과: 살 수 있었는지, 10·20·40일 뒤, 그동안의 최고와 최저, 다음 날 시가와 종가
CRASH = {"004690": "삼천리", "017390": "서울가스", "016710": "대성홀딩스", "003100": "선광", "004360": "세방", "032190": "다우데이타", "003380": "하림지주", "030210": "다올투자증권"}
CASE = "https://www.mt.co.kr/society/2026/05/09/2026050810363097542"  # 2023년 4월 주가조작 사건 기사
np.seterr(all="ignore")
W = ""  # 작업 폴더
kept = {}
Pool = get_context("fork").Pool  # 일꾼이 작업 폴더를 그대로 물려받는다


def get(name, lazy=False):
    """작업 폴더의 배열. 한 번 읽은 것은 다시 쓴다"""
    if name not in kept:
        kept[name] = np.load(f"{W}/{name}.npy", mmap_mode="r" if lazy else None)
    return kept[name]


def put(name, a):
    np.save(f"{W}/{name}.npy", a)


def done(name):
    return os.path.exists(f"{W}/{name}.npy")


# ── 1. 자료를 날짜 x 종목 격자로 ─────────────────────────────────────────
def year(a):
    folder, y = a
    d = pd.read_parquet(f"{folder}/m{y}.parquet")
    d = d[[c for c in ("Date", "Code", "Name", "Dept", "MarketId", *RAW) if c in d.columns]]
    d["Code"] = d.Code.astype(str).str.zfill(6)
    d = d[d.MarketId.isin(["STK", "KSQ"]) & (d.Code.str[-1] == "0") & (d.Close > 0)]  # 보통주만
    d["Date"] = pd.to_datetime(d.Date).dt.strftime("%Y-%m-%d")
    d["bad"] = d.Dept.astype(str).str.contains("관리종목|투자주의환기|SPAC") | d.Name.astype(str).str.contains("스팩")
    return d.drop_duplicates(["Date", "Code"])


def grid(folder, pool):
    d = pd.concat(pool.map(year, [(folder, y) for y in range(2000, LAST + 1)]))
    ix = [pd.concat(pd.read_csv(f"{folder}/{s}-{y}.csv", encoding="utf-8-sig") for y in range(2000, LAST + 1)).assign(Date=lambda x: x.Date.str[:10])
          .drop_duplicates("Date").set_index("Date") for s in ("ks11", "kq11")]
    days = [x for x in sorted(d.Date.unique()) if x in ix[0].index and x in ix[1].index]
    codes = sorted(d.Code.unique())
    d = d[d.Date.isin(days)]
    at = d.Date.map({x: i for i, x in enumerate(days)}).values, d.Code.map({x: i for i, x in enumerate(codes)}).values

    def table(v, fill, kind):
        a = np.full((len(days), len(codes)), fill, kind)
        a[at] = v
        return a
    g = {k: table(d[k].astype(float).values, np.nan, np.float64 if k in ("Volume", "Amount", "Marcap") else np.float32) for k in RAW}
    for k in RAW:
        put(k, g[k])
    put("bad", table(d.bad.values, 0, np.int8))
    put("idx", np.array([[x.loc[k, c] for k in days] for x in ix for c in ("Open", "Close")], float))  # 코스피 시가·종가, 코스닥 시가·종가
    name = d.sort_values("Date").drop_duplicates("Code", keep="last").set_index("Code").Name
    with open(f"{W}/ids.json", "w", encoding="utf-8") as f:
        json.dump({"days": days, "codes": codes, "names": [str(name[c]) for c in codes]}, f, ensure_ascii=False)
    # 시험에서 사고팔 가격: 기준가로 이어 붙인 시가·고가·저가·종가. 거래가 없던 날은 빈칸
    C, ch = (g[k].astype(float) for k in ("Close", "Changes"))
    has = C > 0
    r = np.where(has & (C - ch > 0), C / (C - ch), 1.)
    r = np.where(np.isfinite(r) & (r > .05) & (r < 20), r, 1.)
    r[np.argmax(has, 0), np.arange(len(codes))] = 1.
    k = np.where(has, np.cumprod(r, 0) / np.where(has, C, 1), np.nan)
    k /= np.array([k[np.nonzero(has[:, j])[0][-1], j] for j in range(len(codes))])
    o, h, l = (g[x].astype(float) for x in ("Open", "High", "Low"))
    o = np.where(o > 0, o, C)
    h, l = np.fmax(np.where(h > 0, h, C), np.fmax(o, C)), np.fmin(np.where(l > 0, l, C), np.fmin(o, C))
    for n, z in (("aO", o), ("aH", h), ("aL", l), ("aC", C)):
        put(n, np.where((g["Volume"] > 0) & (g["Amount"] > 0), z * k, np.nan).astype(np.float32))


# ── 2. 신호와 그 뒤의 결과 ────────────────────────────────────────────
@nb.njit(cache=True)
def top(a, i, n):
    """i번째까지 n개 가운데 가장 큰 값과 그 자리 (같으면 나중 것)"""
    m, k = -1e30, i
    for j in range(max(0, i - n + 1), i + 1):
        if a[j] >= m:
            m, k = a[j], j
    return m, k


@nb.njit(cache=True)
def low(a, i, n):
    m, k = 1e30, i
    for j in range(max(0, i - n + 1), i + 1):
        if a[j] <= m:
            m, k = a[j], j
    return m, k


@nb.njit(cache=True)
def slope(a, i, n):
    x, m, xx, xy = (n - 1) / 2., 0., 0., 0.
    for j in range(n):
        m += a[i - n + 1 + j]
    m /= n
    for j in range(n):
        xx += (j - x) ** 2
        xy += (j - x) * (a[i - n + 1 + j] - m)
    return xy / xx


@nb.njit(cache=True)
def spot(v, a, b):
    return (v - a) / (b - a) if b > a else .5


# 앞에서부터 더해 둔 값: 거래량, 거래대금, 종가, OBV, CLV x 거래량, CLV, 오른 날과 내린 날 거래량, 등락률, 그 제곱, 하루 폭, 아래·위 꼬리, 그날 평균 단가 대비,
# 거래대금당 움직임, 거래량 제곱, 회전율, 밤사이, 장중, 오른 날, 상한가, 10% 넘게 오른 날, 주가는 그대로 거래량만 두 배인 날, 긴 윗꼬리를 남긴 날(매집봉)
VOL, AMT, CLS, OBV, ACD, CLV, UPV, DNV, RET, SQ, RNG, TAIL, HEAD, VWP, ILL, VV, TRN, OVN, DAY, UPS, LIM, BIG, SOAK, SPIKE = range(24)


@nb.njit(cache=True)
def last(S, k, i, n, skip=0):
    """S[k]의 skip일 전까지 n일 합"""
    return S[k, i + 1 - skip] - S[k, i + 1 - skip - n]


@nb.njit(cache=True)
def history(D, O, H, L, C, V, A, M, bad, wide, ndays, nx, ny):
    """한 종목의 거래가 있던 날마다 [신호 NAMES], [결과 AFTER], 살펴볼 만한 날인지. wide: 가격제한폭이 30%가 된 날"""
    n = len(C)
    X, Y, keep = np.full((n, nx), np.nan, np.float32), np.full((n, ny), np.nan, np.float32), np.zeros(n, np.bool_)
    S, r, surge, lv = np.zeros((24, n + 1)), np.zeros(n), np.zeros(n), np.log(np.maximum(V, 1.))
    for i in range(n):
        p = C[i - 1] if i else C[i]
        r[i] = C[i] / p - 1 if i else 0.
        w, lo, hi, avg = H[i] - L[i], min(O[i], C[i]), max(O[i], C[i]), A[i] / V[i]
        cl = ((C[i] - L[i]) - (H[i] - C[i])) / w if w > 0 else 0.
        s = 1. if C[i] > p * (1 + 1e-6) else (-1. if C[i] < p * (1 - 1e-6) else 0.)
        v20 = (S[VOL, i] - S[VOL, i - 20]) / 20 if i >= 20 else 1e30
        for k, v in enumerate((V[i], A[i], C[i], s * V[i], cl * V[i], cl, V[i] if s > 0 else 0., V[i] if s < 0 else 0., r[i], r[i] * r[i], (max(H[i], p) - min(L[i], p)) / p,
                               (lo - L[i]) / w if w > 0 else 0., (H[i] - hi) / w if w > 0 else 0., C[i] / avg - 1 if avg > 0 else 0., abs(r[i]) / max(A[i], 1e5) * 1e9, V[i] * V[i],
                               A[i] / M[i] if M[i] > 0 else 0., O[i] / p - 1, C[i] / O[i] - 1, 1. if s > 0 else 0., 1. if r[i] >= (.145 if D[i] < wide else .29) else 0.,
                               1. if r[i] >= .10 else 0., 1. if V[i] >= 2 * v20 and abs(r[i]) < .03 else 0.,
                               1. if V[i] >= 3 * v20 and H[i] / p - 1 >= .08 and w > 0 and (H[i] - hi) / w >= .5 and r[i] < .10 else 0.)):
            S[k, i + 1] = S[k, i] + v
        surge[i] = r[i] if V[i] >= 4 * v20 and r[i] >= .10 and C[i] > O[i] else 0.
    for i in range(125, n - 1):
        if bad[i] or D[i] - D[i - 120] > 132 or M[i] < 3e10 or last(S, AMT, i, 20) / 20 < 3e8 or A[i] < 5e7:
            continue
        keep[i], c, x, yr = True, C[i], X[i], min(250, i + 1)
        # 등락률, 고저폭, 구간 안의 위치
        h20, l20, h60, l60, hy, ly = top(H, i, 20)[0], low(L, i, 20)[0], top(H, i, 60)[0], low(L, i, 60)[0], top(H, i, yr)[0], low(L, i, yr)[0]
        a20, b20, a60, b60, a120, b120 = top(C, i, 20)[0], low(C, i, 20)[0], top(C, i, 60)[0], low(C, i, 60)[0], top(C, i, 120)[0], low(C, i, 120)[0]
        x[0] = r[i]
        for k, z in enumerate((3, 5, 10, 20, 40, 60, 120)):
            x[1 + k] = c / C[i - z] - 1
        if i >= 250 and D[i] - D[i - 250] < 275:
            x[8] = c / C[i - 250] - 1
        x[9], x[10], x[11], x[12] = top(H, i, 10)[0] / low(L, i, 10)[0] - 1, h20 / l20 - 1, top(H, i, 40)[0] / low(L, i, 40)[0] - 1, h60 / l60 - 1
        x[13], x[14] = a20 / b20 - 1, a60 / b60 - 1
        x[15], x[16], x[17] = spot(c, l20, h20), spot(c, l60, h60), spot(c, ly, hy)
        x[18], x[19], x[20] = c / a60 - 1, c / top(C, i, yr)[0] - 1, c / low(C, i, yr)[0] - 1
        # 변동성, 이동평균
        sd = np.zeros(3)
        for k, z in enumerate((20, 60, 120)):
            x[21 + k] = sd[k] = np.sqrt(max(0., last(S, SQ, i, z) / z - (last(S, RET, i, z) / z) ** 2))
        x[24] = sd[0] / sd[2] if sd[2] > 0 else np.nan
        x[25] = last(S, RNG, i, 5) / 5 / (last(S, RNG, i, 60) / 60) if last(S, RNG, i, 60) > 0 else np.nan
        m5, m20, m60, m120 = last(S, CLS, i, 5) / 5, last(S, CLS, i, 20) / 20, last(S, CLS, i, 60) / 60, last(S, CLS, i, 120) / 120
        mid = (m5 + m20 + m60 + m120) / 4
        x[26], x[27], x[28] = c / m20 - 1, c / m60 - 1, c / m120 - 1
        x[29] = np.sqrt(((m5 - mid) ** 2 + (m20 - mid) ** 2 + (m60 - mid) ** 2 + (m120 - mid) ** 2) / 4) / c
        x[30], x[31], x[32], x[33] = top(r, i, 20)[0], top(r, i, 60)[0], last(S, LIM, i, yr), last(S, BIG, i, yr)
        # 거래량이 늘고 준 정도: 최근 며칠의 평균이 그 앞 며칠의 평균의 몇 배인지
        v20, v60 = last(S, VOL, i, 20) / 20, last(S, VOL, i, 60) / 60
        x[34] = np.log(V[i] / (last(S, VOL, i, 20, 1) / 20))
        for k, (q, z) in enumerate(((3, 20), (5, 20), (5, 60), (10, 60), (20, 60), (20, 100))):
            x[35 + k] = np.log(last(S, VOL, i, q) / q / (last(S, VOL, i, z, q) / z))
        if i >= 249:
            x[41] = np.log(v60 / (last(S, VOL, i, 190, 60) / 190))
        for k, (q, z) in enumerate(((4, 64), (9, 69), (19, 119))):
            x[42 + k] = np.log(max(np.median(V[i - q:i + 1]), 1.) / max(np.median(V[i - z:i - q]), 1.))
        many, cnt = 1.5 * (last(S, VOL, i, 60, 20) / 60), 0
        for k in range(20):
            cnt += V[i - k] > many
            if k == 4:
                x[45] = cnt
            elif k == 9:
                x[46] = cnt
        x[47], x[48], x[49], x[50] = cnt, slope(lv, i, 10), slope(lv, i, 20), last(S, VOL, i, 3) / 3 / top(V, i, 20)[0]
        x[51] = np.sqrt(max(0., last(S, VV, i, 20) / 20 - v20 * v20)) / v20
        x[52], x[53], x[54] = np.log(last(S, AMT, i, 20) / 20), np.log(max(last(S, TRN, i, 20) / 20, 1e-7)), np.log(max(last(S, TRN, i, yr) / yr, 1e-7))
        # CLV(하루 고저폭 안에서 종가의 위치), 자금 흐름(CMF), OBV
        for k, z in enumerate((1, 5, 10, 20)):
            x[55 + k] = last(S, CLV, i, z) / z
        for k, z in enumerate((5, 10, 20, 60)):
            x[59 + k], x[63 + k] = last(S, ACD, i, z) / last(S, VOL, i, z), last(S, OBV, i, z) / last(S, VOL, i, z)
        x[67] = last(S, OBV, i, 120) / last(S, VOL, i, 120)
        p60, p120, ob, ac = spot(c, b60, a60), spot(c, b120, a120), S[OBV], S[ACD]
        x[68] = spot(ob[i + 1], low(ob, i + 1, 60)[0], top(ob, i + 1, 60)[0])
        x[70] = spot(ob[i + 1], low(ob, i + 1, 120)[0], top(ob, i + 1, 120)[0])
        x[74] = spot(ac[i + 1], low(ac, i + 1, 60)[0], top(ac, i + 1, 60)[0])
        x[69], x[71], x[75] = x[68] - p60, x[70] - p120, x[74] - p60
        x[72] = np.log((last(S, UPV, i, 20) + v20) / (last(S, DNV, i, 20) + v20))
        x[73] = np.log((last(S, UPV, i, 60) + v60) / (last(S, DNV, i, 60) + v60))
        # 평균 매수 단가: 최근 며칠(VWAP)과 어떤 날부터(AVWAP. 저점, 거래량이 가장 많던 날, 고점)
        x[76], x[77] = last(S, VWP, i, 1), last(S, VWP, i, 5) / 5
        most = top(V, i, 60)[1]
        for k, j in enumerate((i - 19, i - 59, i - 119, low(L, i, 60)[1], low(L, i, 120)[1], most, top(V, i, 120)[1], top(H, i, 120)[1], top(H, i, yr)[1])):
            x[78 + k] = c / ((S[AMT, i + 1] - S[AMT, j]) / (S[VOL, i + 1] - S[VOL, j])) - 1
        x[87] = i - most
        # 거래량만 는 날, 매집봉, 기준봉, 꼬리, 밤사이와 장중
        x[88], x[89], x[90] = last(S, SOAK, i, 20), last(S, SOAK, i, 60), np.log(max(x[10], .01)) - x[39]
        x[91] = np.log(max(last(S, ILL, i, 5) / 5, 1e-6) / max(last(S, ILL, i, 60) / 60, 1e-6))
        x[92], x[93], x[94] = last(S, SPIKE, i, 20), last(S, SPIKE, i, 60), 0
        for k in range(1, 21):
            if surge[i - k] > 0:
                x[94] = surge[i - k]
                break
        x[95], x[96], x[97], x[98] = last(S, TAIL, i, 5) / 5, last(S, TAIL, i, 20) / 20, last(S, HEAD, i, 5) / 5, last(S, HEAD, i, 20) / 20
        x[99], x[100], x[101], x[102], x[103] = last(S, UPS, i, 10), last(S, UPS, i, 20), last(S, OVN, i, 20), last(S, DAY, i, 20), np.log(M[i])
        # 결과: 다음 거래일 시가에 샀을 때
        y = Y[i]
        y[0] = 0
        if D[i + 1] != D[i] + 1:
            continue
        e, cap = O[i + 1], .145 if D[i + 1] < wide else .29
        y[0] = 0. if (H[i + 1] <= L[i + 1] and e / c - 1 >= cap - .01) or e / c - 1 >= cap else 1.
        j = i
        for k, z in enumerate((10, 20, 40)):
            if D[i] + z < ndays:
                while j < n - 1 and D[j] < D[i] + z:
                    j += 1
                y[1 + k] = C[j] / e - 1  # 그날 거래가 없으면 다시 거래된 첫날, 상장폐지면 마지막 종가
        up, dn, j = -1., 1., i + 1
        for z in (10, 40):
            if D[i] + z >= ndays:
                break
            while j < n and D[j] <= D[i] + z:
                up, dn, j = max(up, H[j] / e - 1), min(dn, L[j] / e - 1), j + 1
            if z == 10:
                y[4] = up
            else:
                y[5], y[6] = up, dn
        y[7], y[8] = O[i + 1] / c - 1, C[i + 1] / c - 1
    return X, Y, keep


def tape(j, g):
    """한 종목에서 거래가 있던 날의 {D 날, O H L C 기준가로 이어 붙인 가격, V 거래량, A 거래대금, M 시가총액, bad}"""
    c, v = np.array(g["Close"][:, j], float), np.array(g["Volume"][:, j])
    d = np.nonzero(c > 0)[0]
    if len(d) < 150:
        return None
    c, ch, v, a, m, bad = c[d], np.array(g["Changes"][d, j], float), v[d], *(np.array(g[k][d, j]) for k in ("Amount", "Marcap", "bad"))
    r = np.where(c - ch > 0, c / (c - ch), 1.)
    r[0] = 1.
    adj = c[0] * np.cumprod(np.where(np.isfinite(r) & (r > .05) & (r < 20), r, 1.))
    k = adj / c * (c[-1] / adj[-1])
    o, h, l = (np.array(g[x][d, j], float) for x in ("Open", "High", "Low"))
    o = np.where(o > 0, o, c)
    h, l = np.fmax(np.where(h > 0, h, c), np.fmax(o, c)), np.fmin(np.where(l > 0, l, c), np.fmin(o, c))
    t = (v > 0) & (a > 0)
    return None if t.sum() < 150 else {"D": d[t], "bad": bad[t]} | {n: z[t].astype(float) for n, z in zip("OHLCVAM", (o * k, h * k, l * k, c * k, v / k, a, m))}


def part(a):
    (lo, hi), days = a, json.load(open(f"{W}/ids.json"))["days"]
    g, out, wide = {k: get(k, True) for k in (*RAW, "bad")}, [], int(np.searchsorted(days, "2015-06-15"))
    for j in range(lo, hi):
        s = tape(j, g)
        if s:
            X, Y, keep = history(*(s[k] for k in "DOHLCVAM"), s["bad"], wide, len(days), len(NAMES), len(AFTER))
            out.append((X[keep], Y[keep], s["D"][keep].astype(np.int32), np.full(keep.sum(), j, np.int32)))
    return [np.concatenate(z) for z in zip(*out)]


def signals(pool):
    e = np.linspace(0, get("Close", True).shape[1], 41).astype(int)
    X, Y, d, c = (np.concatenate(z) for z in zip(*pool.map(part, list(zip(e[:-1], e[1:])), 1)))
    o = np.lexsort((c, d))
    for k, v in (("d", d), ("c", c), *((f"f_{k}", X[:, i]) for i, k in enumerate(NAMES)), *((f"y_{k}", Y[:, i]) for i, k in enumerate(AFTER))):
        put(k, v[o])


class Rows:
    """긴 표: 살펴본 (날, 종목)마다 한 줄. 날 순서, 같은 날은 종목 순서"""

    def __init__(self):
        ids = json.load(open(f"{W}/ids.json"))
        self.days, self.codes, self.names = (np.array(ids[k]) for k in ("days", "codes", "names"))
        self.d, self.c, self.idx = get("d"), get("c"), get("idx")
        self.start = np.searchsorted(self.d, np.arange(len(self.days) + 1))
        self.year = np.array([int(x[:4]) for x in self.days])[self.d]
        self.month = np.array([int(x[:4]) * 12 + int(x[5:7]) for x in self.days])[self.d]
        self.buy = get("y_buy") > 0
        self.f = lambda k: get(f"f_{k}")

    def span(self, a, b):
        return (self.year >= a) & (self.year <= b)

    def at(self, day):
        return int(np.searchsorted(self.days, day))


def rows():
    if "rows" not in kept:
        kept["rows"] = Rows()
    return kept["rows"]


# ── 3. 견줄 평균과 순위 ─────────────────────────────────────────────
@nb.njit(cache=True)
def order(x, ok, start, whole):
    """날마다 순위. whole이면 0~250의 정수(같은 값은 평균 순위, 값이 없으면 125), 아니면 0~1"""
    o = np.full(len(x), 125. if whole else np.nan)
    for t in range(len(start) - 1):
        ix = np.array([i for i in range(start[t], start[t + 1]) if ok[i] and np.isfinite(x[i])])
        n = len(ix)
        if n < 30:
            continue
        v = x[ix]
        s, i = np.argsort(v), 0
        while i < n:
            j = i
            while j + 1 < n and v[s[j + 1]] == v[s[i]]:
                j += 1
            for k in range(i, j + 1):
                o[ix[s[k]]] = np.floor(250 * ((i + j) / 2) / (n - 1) + .5) if whole else ((i + j) / 2 + .5) / n
            i = j + 1
    return o


def place(k):
    put(f"q_{k}", order(np.load(f"{W}/f_{k}.npy"), np.ones(len(get("d")), bool), rows().start, True).astype(np.uint8))


def peers():
    """결과마다 그날 살 수 있던 모든 종목의 평균(a_)과, 변동성 10단계 x 크기 3단계로 나눈 비슷한 종목의 평균(m_)"""
    R = rows()
    rv, rc = (order(R.f(k).astype(float), R.buy, R.start, False).astype(np.float32).astype(np.float16).astype(np.float32) for k in ("vol60", "lcap"))
    ok, n = R.buy & np.isfinite(rv) & np.isfinite(rc), len(R.days)
    cell = np.where(ok, np.minimum((rv * 10).astype(int), 9) * 3 + np.minimum((rc * 3).astype(int), 2), 0) + R.d.astype(np.int64) * 30
    y = lambda k: get(f"y_{k}")
    won = lambda v, hit: np.where(np.isfinite(v), hit.astype(float), np.nan)
    out = {f"r{h}": np.clip(y(f"r{h}").astype(float), -1, 3) for h in AIM}
    out |= {"up": won(y("mfe40"), y("mfe40") >= .3), "dn": won(y("mae40"), y("mae40") <= -.15)}  # 40거래일 안에 30% 넘게 오른 적, 15% 넘게 내린 적
    for k, v in out.items():
        q = ok & np.isfinite(v)
        mean = lambda g, size: np.bincount(g[q], v[q], size) / np.bincount(g[q], minlength=size)
        put(f"t_{k}", v.astype(np.float32))
        put(f"m_{k}", np.where(ok, mean(cell, n * 30)[cell], np.nan).astype(np.float32))
        put(f"a_{k}", mean(R.d, n)[R.d].astype(np.float32))


# ── 4. 배우기 ──────────────────────────────────────────────────────
def learn(a):
    """kind: mix 그날 전체 평균과 견준 것, mixm 비슷한 종목과 견준 것. y년부터 두 해에 쓸 나무를 그 전 자료로 배운다. y가 LAST 뒤면 사이트에 쓸 나무다"""
    import lightgbm as lgb
    kind, y = a
    R = rows()
    I = np.nonzero(R.span(2003, LAST))[0]
    d = R.d[I]
    end = d[R.year[I] >= y].min() if y <= LAST else len(R.days)
    g = lambda p, h: get(f"{p}_r{h}", True)[I].astype(float)
    aim = sum(np.clip(g("t", h) - g("a" if kind == "mix" else "m", h), lo, hi) * w for h, (w, lo, hi) in AIM.items())
    fit = (d < end - 62) & (d % 4 == y % 4) & R.buy[I] & np.isfinite(aim)  # 이어진 날은 거의 같은 자료라 나흘에 하루만 쓴다
    X = np.empty((fit.sum(), len(NAMES)), np.uint8)
    for j, k in enumerate(NAMES):
        X[:, j] = get(f"q_{k}", True)[I[fit]]
    data = lgb.Dataset(X, aim[fit], params={"max_bin": 255, "verbose": -1})
    use = {"objective": "regression", "learning_rate": .05, "num_leaves": 31, "min_data_in_leaf": 2000, "feature_fraction": .5, "bagging_fraction": .6,
           "bagging_freq": 1, "lambda_l2": 10, "num_threads": 2, "verbose": -1, "max_bin": 255}
    trees = [lgb.train(use | {"seed": s}, data, 150) for s in range(2)]
    if y > LAST:
        return kind, [table(t.model_to_string()) for t in trees]
    test = I[(R.year[I] >= y) & (R.year[I] <= y + 1)]
    X = np.empty((len(test), len(NAMES)), np.uint8)
    for j, k in enumerate(NAMES):
        X[:, j] = get(f"q_{k}", True)[test]
    return kind, test, np.mean([t.predict(X, num_threads=2) for t in trees], 0)


def table(text):
    """배운 나무를 사이트가 읽을 표로 바꾼다. 가지마다 값도 남겨 어떤 신호가 점수를 얼마나 바꿨는지 알 수 있게 한다"""
    g = {k: [] for k in ("root", "f", "t", "l", "r", "v", "leaf")}
    for b in text.split("\nTree=")[1:]:
        q = dict(x.split("=", 1) for x in b.split("\n") if "=" in x)
        num = lambda k, kind: [kind(x) for x in q.get(k, "").split()]
        bn, bl = len(g["f"]), len(g["leaf"])
        to = lambda x: x + bn if x >= 0 else ~(~x + bl)
        g["root"].append(bn if int(q["num_leaves"]) > 1 else ~bl)
        if int(q["num_leaves"]) > 1:
            if any(int(x) & 1 or int(x) >> 2 for x in q["decision_type"].split()):
                raise ValueError("크기를 견주는 갈림길만 쓸 수 있습니다")
            g["f"] += num("split_feature", int)
            g["t"] += [int(x + 1e-9) if x >= 0 else -1 for x in num("threshold", float)]
            g["l"] += [to(x) for x in num("left_child", int)]
            g["r"] += [to(x) for x in num("right_child", int)]
            g["v"] += [round(x, 7) for x in num("internal_value", float)]
        g["leaf"] += [round(x, 7) for x in num("leaf_value", float)]
    return g


def walk(pool):
    """두 해마다 새로 배운 점수. 두 가지를 그날 안에서 표준화해 더한다"""
    R, out = rows(), {k: np.full(len(get("d")), np.nan, np.float32) for k in ("mix", "mixm")}
    for kind, i, v in pool.imap_unordered(learn, [(k, y) for y in range(OLD[0], LAST + 1, 2) for k in out], 1):
        out[kind][i] = v
    total, n = np.zeros(len(R.d)), len(R.days)
    for v in out.values():
        q = np.isfinite(v)
        cnt = np.maximum(np.bincount(R.d[q], minlength=n), 1)
        mean = np.bincount(R.d[q], v[q], n) / cnt
        total += (v - mean[R.d]) / np.maximum(np.sqrt(np.bincount(R.d[q], (v[q] - mean[R.d[q]]) ** 2, n) / cnt)[R.d], 1e-9)
    put("score", total.astype(np.float32))


# ── 5. 굴려 보기 ────────────────────────────────────────────────────
@nb.njit(cache=True)
def trade(start, code, S, cut, O, H, L, C, V, listed, t0, t1, n, cost, depth, stop, least, most):
    """flow.move·decide와 같은 차례로 굴린다. 어제 종가의 점수로 정해 오늘 시가에 먼저 팔고 산다.
    start·code: 날마다 살 차례, S·cut: 점수와 그날의 기준선(아래로 내려가면 판다), least·most: 적어도, 많아야 가지고 있을 날수"""
    cash, old, stuck = 1., 1., 0.
    pos, day, gone = np.full(n, -1), np.zeros(n, np.int64), np.zeros(n, np.int64)
    share, paid, last, nav = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(t1 - t0)
    log = []
    for t in range(t0, t1):
        for s in range(n):
            j, held = pos[s], t - day[s]
            if j < 0 or not (held >= most or (held >= least and not S[t - 1, j] >= cut[t - 1]) or (stop > 0 and last[s] < paid[s] * (1 - stop))):
                continue
            o = O[t, j]
            if o > 0 and V[t, j] > 0:
                if H[t, j] <= L[t, j] and o / last[s] - 1 < -.14:
                    continue  # 하한가로 잠겨 못 판다
            elif gone[s] >= 9 and not listed[t, j]:
                o = last[s]  # 상장폐지: 마지막 가격에 정리한다
            else:
                continue  # 거래정지: 다시 거래될 때까지 묶인다
            cash += share[s] * o * (1 - cost / 2)
            log.append((j, day[s], t, o / paid[s] - 1))
            pos[s] = -1
        for k in range(start[t - 1], min(start[t], start[t - 1] + depth)):
            free, j, o = np.nonzero(pos < 0)[0], code[k], O[t, code[k]]
            if not len(free):
                break
            if np.any(pos == j) or not (o > 0 and V[t, j] > 0) or o / C[t - 1, j] - 1 >= (.145 if H[t, j] <= L[t, j] else .295):
                continue  # 이미 담았거나, 거래가 없거나, 상한가로 시작해 살 수 없다
            s, pay = free[0], min(cash, old / n)
            if pay <= 1e-9:
                break
            pos[s], paid[s], share[s], day[s], last[s], gone[s] = j, o, pay * (1 - cost / 2) / o, t, o, 0
            cash -= pay
        v = cash
        still = 0.
        for s in range(n):
            j = pos[s]
            if j < 0:
                continue
            if C[t, j] > 0:
                last[s] = C[t, j]
            gone[s] = 0 if listed[t, j] else gone[s] + 1
            v += share[s] * last[s]
            if not V[t, j] > 0:
                still += share[s] * last[s]
        stuck += still / v
        nav[t - t0] = old = v
    left = [(pos[s], day[s], last[s] / paid[s] - 1, V[t1 - 1, pos[s]] > 0) for s in range(n) if pos[s] >= 0]
    return nav, log, stuck / (t1 - t0), left


def run(span, score, buy, by=None, n=SLOTS, out=OUT, cost=COST, how="open", depth=None, stop=0., least=1, most=9999):
    """span 기간을 굴린 {year 한 해 평균, dd 가장 큰 하락, years {해: [이 방법, 코스피, 코스닥]}, log 판 종목, left 남은 종목, …}
    buy: 살 수 있는 종목, by: 살 차례를 정하는 값, out: 1보다 크면 등수, 아니면 점수의 기준선, how: open 다음 날 시가, close 다음 날 종가, late 이틀 뒤 시가"""
    R = rows()
    al, by = R.span(*span) & np.isfinite(score), score if by is None else by
    S = np.full((len(R.days), len(R.codes)), np.nan, np.float32)
    S[R.d[al], R.c[al]] = score[al]
    i = np.nonzero(al & buy)[0]
    i = i[np.lexsort((-by[i], R.d[i]))]
    start, cut = np.searchsorted(R.d[i], np.arange(len(R.days) + 2)), np.full(len(R.days), float(out))
    if out > 1:
        cut = np.array([score[i[a + min(b - a, out) - 1]] if b - a > 50 else -np.inf for a, b in zip(start[:-2], start[1:-1])])
    if how == "late":
        start, S, cut = np.r_[0, start[:-1]], np.vstack([S[:1] * np.nan, S[:-1]]), np.r_[-np.inf, cut[:-1]]
    O, H, L, C = (get(k) for k in ("aO", "aH", "aL", "aC"))
    if "V" not in kept:
        kept["V"], kept["listed"] = np.nan_to_num(get("Volume", True)).astype(np.float32), get("Close", True) > 0
    t0, t1 = R.at(f"{span[0]}-01-01"), R.at(f"{span[1]}-12-32")
    nav, log, stuck, left = trade(start, R.c[i].astype(np.int64), S, cut, C if how == "close" else O, H, L, C, kept["V"], kept["listed"], t0, t1, n, cost, depth or n, float(stop), least, most)
    line = [np.r_[1., nav], *(R.idx[k, t0 - 1:t1] for k in (1, 3))]
    when = np.array([int(x[:4]) for x in R.days[t0:t1]])
    years = {int(y): [float(100 * (x[q[-1] + 1] / x[q[0]] - 1)) for x in line] for y in np.unique(when) for q in [np.nonzero(when == y)[0]]}
    net = [100 * ((1 + x[3]) * (1 - cost / 2) ** 2 - 1) for x in log]
    return {**dict(zip(("year", "kospi", "kosdaq"), (float(100 * ((x[-1] / x[0]) ** (250 / len(nav)) - 1)) for x in line))),
            "dd": float(100 * (line[0] / np.maximum.accumulate(line[0]) - 1).min()), "years": years, "log": log, "net": np.array(net), "stuck": 100 * stuck, "left": left}


def liquid():
    return (rows().f("lamt20") > np.log(AMOUNT)) & (rows().f("lcap") > np.log(CAP))


def level(span, score):
    """그날 살핀 종목 안에서 점수가 아래에서 어디쯤인지 (0~1)"""
    R = rows()
    o, n = np.lexsort((score, R.d)), np.diff(R.start)
    p = np.full(len(R.d), np.nan, np.float32)
    p[o] = (np.arange(len(R.d)) - R.start[R.d[o]]) / np.maximum(n[R.d[o]] - 1, 1)
    p[~(R.span(*span) & np.isfinite(score))] = np.nan
    return p


def shape():
    """횡보하는 종목, 그 가운데 최근 5일 거래량이 앞 60일 평균의 1.5배를 넘은 종목 (flow.calm, flow.busy)"""
    f = rows().f
    calm = (f("box20") <= .20) & (np.abs(f("r20")) <= .08)
    return calm, calm & (np.exp(f("v5_60")) > 1.5)


def job(a):
    """시험 하나. 여러 개를 나란히 돌린다"""
    kind, span, key, seed = a
    R, liq = rows(), liquid()
    if kind == "main":
        return run(span, get("score"), liq, **key)
    if kind == "part":  # 대상 종목을 무작위로 4분의 3만 남긴다. 등수도 그만큼 줄어든다
        rg, out = np.random.default_rng(seed), []
        for _ in range(6):
            some = np.where((rg.random(len(R.codes)) < .75)[R.c], get("score"), np.nan).astype(np.float32)
            out.append(run(span, some, liq, out=75, how=key))
        return [[x["year"], sum(v[0] < 0 for v in x["years"].values())] for x in out]
    p, (calm, both) = level(span, get("score")), shape()
    if kind == "quiet":  # 횡보하는 종목 가운데 점수 위쪽 20%를 사서 절반 아래로 내려가면 판다
        some = (np.random.default_rng(1000 + seed).random(len(R.codes)) < .75)[R.c]
        return run(span, p, (both if key == "vol" else calm) & liq & (p >= .8) & some, out=.5, how="close" if key == "close" else "open")["year"]
    q = np.random.default_rng(seed).random(len(R.d)).astype(np.float32)  # alone: 무작위로 열 종목씩 사서 40거래일 뒤에 판다
    return run(span, q, (both if key == "user" else True) & liq, n=10, depth=9999, out=.5, least=40, most=40)["year"]


# ── 6. 어떤 모습 뒤에 올랐나 ────────────────────────────────────────────
def after(mask):
    """mask인 종목을 다음 거래일 시가에 샀을 때. 같은 종목은 20거래일 안에 다시 세지 않는다"""
    R = rows()
    i = np.nonzero(mask & R.buy)[0]
    i = i[np.lexsort((R.d[i], R.c[i]))]
    i = np.sort(i[first(R.c[i], R.d[i], 20)])
    t = lambda k: get(f"t_{k}")[i].astype(float)
    v = {k: t(k) - get(f"m_{k}")[i] for k in ("r20", "r40", "up", "dn")}  # 비슷한 종목과의 차이
    # 겹치는 날이 많아 달마다 평균을 내고 건수의 제곱근으로 가중한 t
    q = np.isfinite(v["r40"])
    mo = R.month[i[q]] - R.month[i[q]].min()
    n = np.bincount(mo)
    x, w = np.bincount(mo, v["r40"][q])[n > 0] / n[n > 0], np.sqrt(n[n > 0])
    mu = (x * w).sum() / w.sum()
    r = lambda x, k=1: round(float(x), k)
    return {"n": len(i), "day": r(round(len(i) / len(np.unique(R.d[(R.d >= R.d[i].min()) & (R.d <= R.d[i].max())])), 2)), "r20": r(100 * (np.nanmean(t("r20")) - .004)),
            "r40": r(100 * (np.nanmean(t("r40")) - .004)), "v20": r(100 * np.nanmean(v["r20"]), 2), "v40": r(100 * np.nanmean(v["r40"]), 2),
            "t40": r(mu / np.sqrt((w ** 2 * (x - mu) ** 2).sum()) * w.sum()), "up": r(100 * np.nanmean(t("up"))), "upv": r(100 * np.nanmean(v["up"])),
            "dn": r(100 * np.nanmean(t("dn"))), "dnv": r(100 * np.nanmean(v["dn"]))}


@nb.njit(cache=True)
def first(c, d, gap):
    """종목·날 순서로 놓인 사건에서, 앞서 센 것과 gap 거래일 넘게 떨어진 것만"""
    keep, code, day = np.zeros(len(c), np.bool_), -1, -9999
    for j in range(len(c)):
        if c[j] != code or d[j] - day >= gap:
            keep[j], code, day = True, c[j], d[j]
    return keep


def looks(span):
    """모습과 지표마다 그 뒤 40거래일의 결과"""
    R = rows()
    f, al, (calm, user), p = R.f, R.span(*span), shape(), level(span, get("score"))
    v5, hi, lo, r20, box = np.exp(f("v5_60")), f("hi250"), f("lo250"), f("r20"), f("box20")
    brief, pair = lambda a: [a[k] for k in ("v40", "t40", "up", "dn", "n", "day")], lambda a: [a["v40"], a["t40"]]
    s = {k: after(al & user & m) for k, m in {"user": True, "user_good": p > .8, "user_mid": (p >= .5) & (p <= .8), "user_bad": p < .5, "user_high": hi > -.10, "user_far": hi < -.30}.items()}
    out = {"pattern": {k: brief(v) for k, v in s.items()}, "gap": s["user"]["upv"]}
    # 1년 최저가에서 60% 넘게 오른 종목을, 최고가에서 내려온 정도와 거래량이 줄고 는 것으로 나눈다
    out["where"] = {k: [pair(after(al & (lo > .6) & (hi > a) & (hi <= b) & m)) for m in (v5 < .6, v5 > 1.5)] for k, a, b in
                    (("0~-3", -.03, 0), ("-3~-10", -.10, -.03), ("-10~-20", -.2, -.1), ("-20~-35", -.35, -.2), ("-35~-60", -.6, -.35))}
    r1, v1 = f("r1"), np.exp(f("v1_20"))
    new60 = (f("hi60") >= -1e-6) & (box <= .30) & (v1 > 3) & (r1 < .15) & (r20 - r1 < .08)
    out["famous"] = {k: brief(after(al & m)) for k, m in {
        "bottom_spike": (r1 > .07) & (r1 < .20) & (v1 > 5) & (np.abs(r20 - r1) < .08) & (hi < -.20),  # 바닥에서 거래량 5배 장대양봉
        "high60_only": new60 & (hi < -.20), "mjb3": f("mjb60") >= 3, "obv_div": (f("obvp120") > .97) & (hi < -.10) & calm, "obv_same": (f("obvp120") > .97) & (hi > -.10) & calm,
        "abs6_high": (f("abs60") >= 6) & calm & (hi > -.10), "ma_tight": (f("magap") < .015) & (v5 > 2) & (hi > -.10), "high250": new60 & (hi >= -1e-6)}.items()}
    # 횡보하는 종목 안에서 지표가 낮은 20%와 높은 20%
    out["ind"], i = {}, np.nonzero(calm)[0]
    for k in "v5_60 lamt20 turn250 obv60 clv20 cmf60 vw120 avh250 avv120 hi250 lo250".split():
        o = i[np.lexsort((f(k)[i], R.d[i]))]
        s = np.searchsorted(R.d[o], np.arange(len(R.days) + 1))
        n, q = np.diff(s)[R.d[o]], np.full(len(R.d), 125.)
        q[o] = np.where(n < 20, 125, 250 * (np.arange(len(o)) - s[R.d[o]]) / np.maximum(n - 1, 1))
        out["ind"][k] = [pair(after(al & calm & m)) for m in (q <= 50, q >= 200)]
    out["busy"] = after(al & (get("q_v5_60") >= 200))["v40"]  # 횡보와 상관없이 거래량이 가장 많이 는 20%
    # 1~5위에 든 종목과 살 수 있는 종목 전체
    liq = liquid()
    i = np.nonzero(al & liq & np.isfinite(p))[0]
    i = i[np.lexsort((-get("score")[i], R.d[i]))]
    five = np.zeros(len(R.d), bool)
    five[i[np.arange(len(i)) - np.searchsorted(R.d[i], R.d[i]) < SLOTS]] = True
    out["top"], out["all"] = ({k: v for k, v in after(m).items() if k != "day"} for m in (five, al & liq & (R.d % 5 == 0)))
    mid = lambda v, k=None: [round(float(np.nanmedian(v[m])), k) for m in (five, al & liq)]
    out["looks"] = {"low": mid(100 * lo, 1), "vol": mid(v5, 2), "box": mid(100 * box, 1), "big": mid(f("nbig250")), "cap": mid(np.exp(f("lcap")) / 1e8),
                    "flat": [round(100 * float(calm[m].mean())) for m in (five, al & liq)]}
    return out


def before():
    """급등(다음 날 10% 넘게 오르며 시작해 10거래일 안에 40% 이상) 바로 전의 모습. [보통 날, 급등 직전, 그 가운데 앞선 20일이 조용하던 급등] %"""
    R = rows()
    y, f, (calm, both) = lambda k: get(f"y_{k}"), R.f, shape()
    base = R.buy & R.span(2003, LAST) & np.isfinite(y("mfe10"))
    hot, e = base & ((1 + y("mfe10")) * (1 + y("o1")) - 1 >= .4) & (y("c1") >= .10), []
    for m in (hot, hot & (f("max20") < .10)):
        i = np.nonzero(m)[0]
        i = i[np.lexsort((R.d[i], R.c[i]))]
        e.append(i[np.r_[True, (np.diff(R.c[i]) != 0) | (np.diff(R.d[i]) > 40)]])  # 40거래일 안에 이어진 급등은 처음 한 번만 센다
    see = {"flat": calm, "flat_vol": both, "vol": np.exp(f("v5_60")) > 1.5, "falling": f("r20") < -.15, "rising": f("r20") > .15}
    return {"n": len(e[0]), "calm": len(e[1])} | {k: [round(float(100 * m[i].mean()), 1) for i in (base, *e)] for k, m in see.items()}


# ── 7. 결과 파일 ────────────────────────────────────────────────────
def write(name, data):
    with open(os.path.join(HERE, name), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))


def report(pool, model):
    """과거 성적과 지표별 결과 → flow.json (화면에 나오는 숫자)"""
    R, r1 = rows(), lambda x: round(float(x), 1)
    tests = {"base": {}, "cost1": {"cost": .01}, "close": {"how": "close"}, "late": {"how": "late"}, "ten": {"n": 10}, "r50": {"out": 50}, "r150": {"out": 150}, "stop15": {"stop": .15}}
    todo = [("main", s, v, 0) for s in (OLD, NEW) for v in tests.values()] + [("part", NEW, k, s) for k in ("open", "close", "late") for s in (1, 2, 3, 4)]
    todo += [("quiet", s, k, i) for k in ("base", "close", "vol") for s in (OLD, NEW) for i in range(24)]
    todo += [("alone", s, k, i) for k in ("user", "all") for s, n in ((OLD, 16), (NEW, 24)) for i in range(n)]
    got = {}
    for a, x in zip(todo, pool.imap(job, todo, 1)):
        got.setdefault((a[0], a[1], str(a[2])), []).extend(x if a[0] == "part" else [x])
    see = dict(zip((OLD, NEW), pool.map(looks, (OLD, NEW), 1)))
    out = {"made": str(dt.date.today())}
    name = lambda x: [str(R.names[int(x[0])]), str(R.days[int(x[1])])]
    for key, span in (("old", OLD), ("new", NEW)):
        V = {k: got["main", span, str(v)][0] for k, v in tests.items()}
        b, n = V["base"], len(V["base"]["years"])
        net, log = b["net"], b["log"]
        line = lambda i: [*name(log[i]), str(R.days[int(log[i][2])]), r1(net[i])]
        beat, per = lambda v: sum(x[0] > x[1] and x[0] > x[2] for x in v["years"].values()), lambda v: round(len(v["log"]) / n)
        o, held = np.argsort(net), np.array([x[2] - x[1] for x in log])
        out[key] = {"span": list(span), **{k: r1(b[k]) for k in ("year", "kospi", "kosdaq", "dd")}, "beat": beat(b), "of": n, "years": {y: [r1(x) for x in v] for y, v in b["years"].items()},
                    "tests": {k: [r1(v["year"]), r1(v["dd"]), beat(v), sum(x[0] < 0 for x in v["years"].values()), per(v)] for k, v in V.items()},
                    "trade": {"n": len(log), "win": r1(100 * (net > 0).mean()), "avg": round(float(net.mean()), 2), "mid": r1(np.median(net)), "up": r1(net[net > 0].mean()), "down": r1(net[net <= 0].mean()),
                              "days": r1(held.mean()), "pct": [r1(x) for x in np.percentile(net, [1, 5, 25, 50, 75, 95, 99])], "big30": r1(100 * (net >= 30).mean()), "bad20": r1(100 * (net <= -20).mean()),
                              "worst": [line(i) for i in o[:5]], "best": [line(i) for i in o[::-1][:5]], "per": per(b)},
                    "halt": [line(i) for i in np.nonzero(held >= 200)[0]] + [[*name(x), None, r1(100 * x[2])] for x in b["left"] if not x[3]],
                    "stuck": r1(b["stuck"]), "top": see[span]["top"], "all": see[span]["all"]}
    brief = lambda v: [r1(x) for x in (sum(v) / len(v), min(v), max(v))]
    P = {k: got["part", NEW, k] for k in ("open", "close", "late")}
    out["part"] = {"n": len(P["open"]), **{k: brief([x[0] for x in v]) for k, v in P.items()}, "lose": r1(np.mean([x[1] for x in P["open"]]))}
    both = lambda k: {q: [see[s][k][q] for s in (OLD, NEW)] for q in see[NEW][k]}
    out |= {"pattern": both("pattern"), "where": {k: v[0] + v[1] for k, v in both("where").items()}, "famous": both("famous"), "ind": {k: v[0] + v[1] for k, v in both("ind").items()}, "before": before()}
    for kind, keys in (("quiet", ("base", "close", "vol")), ("alone", ("user", "all"))):
        out[kind] = {k: [brief(got[kind, s, k]) for s in (OLD, NEW)] for k in keys}
    out["pattern"]["user_gap"], out["case"], out["busy"] = see[NEW]["gap"], CASE, [see[s]["busy"] for s in (OLD, NEW)]
    # 2023년 4월에 무너진 여덟 종목: [이름, 4거래일 동안의 등락률, 무너지기 전날의 점수 위치]
    a, z, p, C = R.at("2023-04-21"), R.at("2023-04-27"), level(NEW, get("score")), get("aC")
    at = {c: int(np.nonzero(R.codes == c)[0][0]) for c in CRASH}
    out["crash"] = [[n, r1(100 * (C[z, at[c]] / C[a, at[c]] - 1)), round(float(p[(R.d == a) & (R.c == at[c])][0]), 3)] for c, n in CRASH.items()]
    out["share"], out["looks"] = share(model), see[NEW]["looks"]
    write("flow.json", out)
    return out


def share(model):
    """주제마다 점수를 움직인 정도 (%). 사이트의 계산(flow.score)으로 마지막 해의 다섯 날을 나눠 본다"""
    sys.path.insert(0, os.path.dirname(HERE))
    import flow
    R, tot = rows(), np.zeros(len(THEMES))
    for t in (len(R.days) - k for k in (2, 10, 27, 47, 74)):
        X = np.stack([get(f"q_{k}", True)[R.start[t]:R.start[t + 1]] for k in NAMES], 1).tolist()
        tot += np.abs(flow.score(X, model)[1]).mean(0)
    return dict(zip(THEMES, (round(100 * x / tot.sum(), 1) for x in tot)))


def same(model, n=400):
    """사이트의 계산(flow.measure, flow.place, flow.score)이 여기서 배울 때 쓴 계산과 같은지"""
    sys.path.insert(0, os.path.dirname(HERE))
    import flow
    R, g, worst, t = rows(), {k: get(k, True) for k in (*RAW, "bad")}, {}, len(rows().days) - 2
    for i in np.random.default_rng(0).choice(np.nonzero(R.span(2017, LAST))[0], n, False):  # 가격제한폭이 바뀐 2015년이 1년치 신호에 걸리는 날은 상한가를 세는 기준이 달라 뺀다
        s = tape(R.c[i], g)
        live = flow.measure({k: s[k].tolist() for k in "OHLCVAM"} | {"K": s["D"].tolist()}, int(np.searchsorted(s["D"], R.d[i])) + 1)
        for k in NAMES:
            a, b = live[k], float(R.f(k)[i])
            gap = float(a is not None and np.isfinite(b)) if a is None or not np.isfinite(b) else abs(a - b) / max(1, abs(b))
            worst[k] = max(worst.get(k, 0), gap if (a is None) == (not np.isfinite(b)) else 9)
    bad = {k: v for k, v in worst.items() if v > 1e-3}
    q = slice(R.start[t], R.start[t + 1])
    far = max(abs(x - y) for k in NAMES for x, y in zip(flow.place([None if not np.isfinite(x) else float(x) for x in R.f(k)[q]]), get(f"q_{k}")[q].tolist()))
    print(f"사이트 계산과 견줌: 신호 {n}건의 가장 큰 차이 {max(worst.values()):.1e}", "다른 신호 " + str(bad) if bad else "", f"순위 차이 {far}", flush=True)
    if bad or far:
        raise SystemExit("사이트의 계산(flow.py)과 다릅니다")


def seed(folder):
    """사이트가 시세를 받기 전의 날과 온전히 받지 못한 날의 시세 → flow_seed.json.gz. 지금 상장된 보통주만. 종목마다 날 순서로
    [시가-종가, 고가-종가, 종가-저가, 종가, 전일 대비, 거래량, 거래대금(천 원), 상장 주식 수]"""
    with open(os.path.join(HERE, "..", "site", "data.json"), encoding="utf-8") as f:
        site = json.load(f)
    days, unit = rows().days, 1000
    odd = {*site["partial"], *site["restored"], "2026-08-04", "2026-08-28", "2026-11-25"}  # 뒤의 세 날은 견줘 보고 찾은, 출처의 거래량이 확정치와 다른 날
    m = pd.concat(pd.read_parquet(f"{folder}/m{y}.parquet", columns=["Date", "Code", "Name", "Dept", "Close", "Changes", "Open", "High", "Low", "Volume", "Amount", "Stocks", "MarketId"]) for y in (LAST - 1, LAST))
    m["Date"], m["Code"] = pd.to_datetime(m.Date).dt.strftime("%Y-%m-%d"), m.Code.astype(str).str.zfill(6)
    m = m[(m.Code.str[-1] == "0") & m.MarketId.isin(["STK", "KSQ"]) & (m.Close > 0)]
    now = m[m.Date == m.Date.max()]
    keep = sorted(now[~(now.Name.astype(str).str.contains("스팩") | now.Dept.astype(str).str.contains("SPAC"))].Code)
    m = m[m.Code.isin(keep) & (((m.Date >= days[-290]) & (m.Date < site["dates"][0])) | m.Date.isin(odd))].drop_duplicates(["Date", "Code"])
    when = sorted(m.Date.unique())
    at, out = {x: i for i, x in enumerate(when)}, {c: [0] * len(when) for c in keep}
    num = lambda v: int(v) if float(v).is_integer() else round(float(v), 2)
    for day, c, close, ch, o, h, l, v, a, s in zip(m.Date, m.Code, m.Close, m.Changes, m.Open, m.High, m.Low, m.Volume, m.Amount, m.Stocks):
        o, h, l = (x if x > 0 else close for x in (o, h, l))
        out[c][at[day]] = [num(o - close), num(h - close), num(close - l), num(close), num(ch), num(v), round(a / unit), num(s)]
    with open(os.path.join(HERE, "flow_seed.json.gz"), "wb") as f, gzip.GzipFile("", "wb", 9, f, mtime=0) as z:
        z.write(json.dumps({"days": when, "next": site["dates"][0], "unit": unit, "rows": out}, separators=(",", ":")).encode())


def prepare(folder, work, say):
    """자료, 신호와 결과, 순위, 두 해마다 새로 배운 점수를 작업 폴더에 만든다. 끝낸 단계는 건너뛴다 (low_study.py도 쓴다)"""
    global W
    W = work
    os.makedirs(W, exist_ok=True)
    steps = ((["aC"], "자료", lambda p: grid(folder, p), 4), (["y_c1"], "신호와 결과", signals, 4), (["a_dn"], "견줄 평균", lambda p: peers(), 1),
             ([f"q_{k}" for k in NAMES], "순위", lambda p: p.map(place, NAMES, 1), 4), (["score"], "두 해마다 새로 배운 점수", walk, 2))
    for files, title, step, n in steps:
        if not all(map(done, files)):
            with Pool(n) as pool:  # 단계마다 새로 시작해 메모리를 비운다
                step(pool)
            kept.clear()
        say(title)


def main(folder, work, fill=False):
    t0 = time.time()
    say = lambda x: print(f"{time.time() - t0:5.0f}초 {x}", flush=True)
    prepare(folder, work, say)
    with Pool(2) as pool:
        groups = dict(pool.map(learn, [(k, LAST + 1) for k in ("mix", "mixm")], 1))
    model = {"rule": {"n": SLOTS, "out": OUT, "cap": CAP, "amount": AMOUNT, "cost": COST}, "names": NAMES, "themes": {k: v.split() for k, v in THEMES.items()}, "groups": groups}
    write("flow_model.json", model)
    say("사이트에 쓸 공식")
    same(model)
    with Pool(4) as pool:
        out = report(pool, model)
    say("성적 " + json.dumps({k: [out[k][q] for q in ("year", "kospi", "kosdaq", "dd", "beat", "of")] for k in ("old", "new")}) + " 4분의 3만 " + json.dumps(out["part"]))
    if fill:
        seed(folder)
        say("지난 시세")


if __name__ == "__main__":
    main(*sys.argv[1:3], "--seed" in sys.argv)
