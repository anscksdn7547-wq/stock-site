#!/usr/bin/env python3
"""세력찾기 만들기와 검증 (코스피·코스닥의 모든 보통주). 결과: flow_model.json, flow.json (--seed: flow_seed.json.gz)

거래량과 거래대금이 며칠째 느는데 주가는 아직 급등하지 않은 종목(매집 신호) 가운데 어떤 것이 급등하는지 과거에서 배운다.
급등은 다음 거래일 시가에서 20거래일 안에 한 번이라도 30% 넘게 오른 것이다. 얼마 뒤의 수익률이나 파는 방법은 다루지 않는다.

준비: pip install numpy pandas pyarrow numba lightgbm
실행: python3 research/flow_study.py <자료 폴더> <작업 폴더> [--seed]   (코어 4개로 약 20분, 작업 폴더에 12GB. 끝낸 단계는 건너뛴다)
자료 폴더: daily.py와 같다. 2000년부터 LAST년까지의 mYYYY.parquet, ks11-YYYY.csv, kq11-YYYY.csv (상장폐지 종목 포함)

방법
1. 신호 161가지(THEMES): 거래가 있던 날만 이어 붙여 거래량·거래대금·시가·고가·저가·종가로 150가지를 재고(OLDER, MORE), 함께 움직이는 열 종목의 요즘 움직임
   9가지(KIN)와 주가, 시장을 더한다. 사이트는 같은 계산을 flow.measure와 flow.pack으로 한다. 두 계산이 같은지는 same()이 확인한다.
2. 순위: 그날 살핀 종목(시가총액 300억 원, 20일 평균 거래대금 3억 원 이상) 안에서의 순위 0~250으로 바꾼다.
3. 점수: 주가가 아직 잔잔한 종목(near)만으로, 급등했는지를 결정 나무 묶음(LightGBM)이 배운다. 급등은 네 가지(20일 30%, 10일 20%, 10일 30%, 20일 50%)의 평균으로
   보고, 그날 평균을 기준점으로 주어 '같은 날 다른 종목보다' 급등하는 모습을 배우게 한다. 씨앗 세 개를 평균해 그날 살핀 종목 안에서 표준화한다.
4. 매집 신호(signal): 시가총액 500억 원, 거래대금 5억 원 이상이고 거래가 며칠째 늘었으며 주가는 아직 급등하지 않은 종목. flow.rising, flow.quiet와 같다.
5. 가능성: 매집 신호 종목의 점수와, 시장이 요즘 얼마나 들썩이는지(mood)로 급등 비율을 맞춘 로지스틱 회귀. 15%를 넘으면 모두 목록에 올린다.
   시장이 들썩여 아무 종목의 가능성도 높은 때에는 그 1.2배를 기준선으로 쓴다.

검증
- 1~5와 합격 기준은 모두 2020년까지의 결과로만 정했다. 2021년부터의 결과는 다 정한 뒤에 한 번만 열어 보았다.
  합격 기준: 목록의 급등 비율이 아무 종목의 1.6배를 넘고 해마다 그해 평균보다 높을 것, 짐작한 가능성과 실제의 차이가 5%p 안일 것, 변동과 크기가 비슷한 종목보다 높을 것.
- 기준선을 아무 종목의 1.2배로 올리는 것만은 2021년부터의 결과를 본 뒤에 더했다. 시장이 들썩이는 때 아무 종목과 다름없는 것까지 올라왔기 때문이다.
  넣지 않은 결과(plain)도 함께 적는다.
- 점수는 두 해마다, 가능성은 해마다 그 전 자료로만 새로 배운다. 결과를 아는 데 20거래일이 걸리므로 맞힐 해의 22거래일 전 자료까지만 쓴다.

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
sys.path.insert(0, os.path.dirname(HERE))
import flow  # noqa: E402  사이트의 계산

LAST = 2026
OLD, NEW = (2010, 2020), (2021, LAST)  # 방법을 정한 기간, 다 정한 뒤에 열어 본 기간
WALK, START = 2007, "2026-12-30"  # 이해부터 두 해마다 새로 배운다. 사이트가 목록을 내보내기 시작한 날(flow.START)
# 목록에 올릴 시가총액과 거래대금, 가능성의 기준선(%)과 아무 종목의 몇 배여야 하는지, 적어도 몇 종목, 며칠 안에 얼마나 오르면 급등인지
RULE = {"cap": 5e10, "amount": 5e8, "line": 15, "edge": 1.2, "least": 10, "span": 20, "goal": .3}
RAW = ("Close", "Changes", "Open", "High", "Low", "Volume", "Amount", "Marcap")
OLDER = ("r1 r3 r5 r10 r20 r40 r60 r120 r250 box10 box20 box40 box60 cbox20 cbox60 pos20 pos60 pos250 hi60 hi250 lo250 vol20 vol60 vol120 volc atrc "
         "ma20 ma60 ma120 magap max20 max60 nlim250 nbig250 v1_20 v3_20 v5_20 v5_60 v10_60 v20_60 v20_120 v60_250 vm5_60 vm10_60 vm20_120 nv5 nv10 nv20 "
         "vsl10 vsl20 dry3 vcv20 lamt20 turn20 turn250 clv1 clv5 clv10 clv20 cmf5 cmf10 cmf20 cmf60 obv5 obv10 obv20 obv60 obv120 obvp60 obvd60 obvp120 "
         "obvd120 ud20 ud60 adp60 add60 vw1 vw5 vw20 vw60 vw120 avl60 avl120 avv60 avv120 avh120 avh250 dsv60 abs20 abs60 eff20 illc mjb20 mjb60 gjb20 "
         "lt5 lt20 ut5 ut20 up10 up20 on20 in20 lcap").split()
MORE = ("a1_20 a3_20 a5_20 a5_60 a10_60 v1_5 vsl5 asl5 inc5 min3_20 min5_20 run13 run20 box5 max5 max10 hi20 hi120 ud5 ud10 vw10 avv20 dsv20 turn5 turn1 upd "
        "base15 dsbig dssur nsur tr1 trx gap1 body1 bbw bbr atr20 soak10 v5_5 a5_5 stair clv3 cmf3 obv3 newv60 pv10").split()
KIN = "pr1 pr5 pr20 pbig5 pcor ppair pv5 pmx5 pown5".split()
NAMES = [*MORE, *KIN, *OLDER, "lpx", "kq"]
THEMES = {k: v.split() for k, v in {
    "거래가 느는 모양": "v1_20 v3_20 v5_20 v5_60 v10_60 v20_60 v20_120 v60_250 vm5_60 vm10_60 vm20_120 nv5 nv10 nv20 vsl10 vsl20 dry3 vcv20 a1_20 a3_20 a5_20 a5_60 "
                 "a10_60 a5_5 v1_5 v5_5 vsl5 asl5 inc5 min3_20 min5_20 run13 run20 stair newv60 pv10",
    "사고파는 힘 (OBV, CLV)": "clv1 clv3 clv5 clv10 clv20 cmf3 cmf5 cmf10 cmf20 cmf60 obv3 obv5 obv10 obv20 obv60 obv120 obvp60 obvd60 obvp120 obvd120 ud5 ud10 ud20 ud60 "
                        "adp60 add60 lt5 lt20 ut5 ut20 up10 up20 on20 in20 upd gap1 body1",
    "평균 매수 단가 (VWAP, AVWAP)": "vw1 vw5 vw10 vw20 vw60 vw120 avl60 avl120 avv20 avv60 avv120 avh120 avh250 dsv20 dsv60",
    "지난 급등과 매집의 흔적": "abs20 abs60 soak10 mjb20 mjb60 gjb20 nlim250 nbig250 max60 dsbig dssur nsur",
    "지금 주가의 자리": "r1 r3 r5 r10 r20 r40 r60 r120 r250 pos20 pos60 pos250 hi20 hi60 hi120 hi250 lo250 ma20 ma60 ma120 max5 max10 max20 base15 magap",
    "평소 흔들리는 폭": "box5 box10 box20 box40 box60 cbox20 cbox60 vol20 vol60 vol120 volc atrc atr20 tr1 trx bbw bbr eff20",
    "회사 크기와 손바뀜": "lcap lpx kq lamt20 turn1 turn5 turn20 turn250 illc",
    "함께 움직이는 종목": " ".join(KIN)}.items()}
AFTER = "buy up10 up20 up40 dn20 end20 hit".split()  # 그 뒤의 결과: 살 수 있었는지, 10·20·40거래일 안의 최고, 20거래일 안의 최저와 마지막 종가, 30%를 처음 넘은 것이 며칠째인지
AIM = ("up20", .3), ("up10", .2), ("up10", .3), ("up20", .5)  # 점수가 배우는 네 가지 급등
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
    put("kq", table((d.MarketId == "KSQ").values, 0, np.int8))
    name = d.sort_values("Date").drop_duplicates("Code", keep="last").set_index("Code").Name
    with open(f"{W}/ids.json", "w", encoding="utf-8") as f:
        json.dump({"days": days, "codes": codes, "names": [str(name[c]) for c in codes]}, f, ensure_ascii=False)
    # 목록에 오른 뒤의 결과를 잴 가격: 기준가로 이어 붙인 시가·고가·종가. 거래가 없던 날은 빈칸
    C, ch = (g[k].astype(float) for k in ("Close", "Changes"))
    has = C > 0
    r = np.where(has & (C - ch > 0), C / (C - ch), 1.)
    r = np.where(np.isfinite(r) & (r > .05) & (r < 20), r, 1.)
    r[np.argmax(has, 0), np.arange(len(codes))] = 1.
    k = np.where(has, np.cumprod(r, 0) / np.where(has, C, 1), np.nan)
    k /= np.array([k[np.nonzero(has[:, j])[0][-1], j] for j in range(len(codes))])
    o, h = (g[x].astype(float) for x in ("Open", "High"))
    o = np.where(o > 0, o, C)
    h = np.fmax(np.where(h > 0, h, C), np.fmax(o, C))
    for n, z in (("aO", o), ("aH", h), ("aC", C)):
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
    """한 종목의 거래가 있던 날마다 [신호 OLDER], [결과 AFTER], 살펴볼 만한 날인지. wide: 가격제한폭이 30%가 된 날"""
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
        up, dn, hit, j = -1., 1., 0, i + 1
        for k, z in enumerate((10, 20, 40)):
            if D[i] + z >= ndays:
                break
            while j < n and D[j] <= D[i] + z:
                up, dn = max(up, H[j] / e - 1), min(dn, L[j] / e - 1)
                if not hit and up >= .3:
                    hit = D[j] - D[i]
                j += 1
            y[1 + k] = up
            if z == 20:
                y[4], y[5], y[6] = dn, C[j - 1] / e - 1, hit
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


@nb.njit(cache=True)
def growth(O, H, L, C, V, A, M, keep, nx):
    """며칠짜리 매집과 지난 급등을 더 자세히 재는 신호 MORE. history()가 남긴 날만 채운다"""
    n = len(C)
    X, S = np.full((n, nx), np.nan, np.float32), np.zeros((12, n + 1))  # 거래량, 거래대금, 오른 날과 내린 날 거래량, 회전율, 하루 폭, CLV, CLV x 거래량, OBV, 종가, 그 제곱, 조용히 거래가 는 날
    lv, la, r, tr, wide, far, run = np.log(np.maximum(V, 1.)), np.log(np.maximum(A, 1.)), np.zeros(n), np.zeros(n), np.full(n, np.nan), np.zeros(n), np.zeros(n)
    for i in range(n):
        p = C[i - 1] if i else C[i]
        r[i] = C[i] / p - 1 if i else 0.
        s = 1. if C[i] > p * (1 + 1e-6) else (-1. if C[i] < p * (1 - 1e-6) else 0.)
        w = H[i] - L[i]
        cl = ((C[i] - L[i]) - (H[i] - C[i])) / w if w > 0 else 0.
        tr[i] = (max(H[i], p) - min(L[i], p)) / p
        v20 = (S[0, i] - S[0, i - 20]) / 20 if i >= 20 else 1e30
        for k, v in enumerate((V[i], A[i], V[i] if s > 0 else 0., V[i] if s < 0 else 0., A[i] / M[i] if M[i] > 0 else 0., tr[i], cl, cl * V[i], s * V[i], C[i], C[i] * C[i],
                               1. if V[i] >= 1.5 * v20 and abs(r[i]) < .03 else 0.)):
            S[k, i + 1] = S[k, i] + v
        if i:  # 며칠째 이어서 오르거나(+) 내리는지(-)
            run[i] = (run[i - 1] + 1 if run[i - 1] > 0 else 1) if s > 0 else (run[i - 1] - 1 if run[i - 1] < 0 else -1) if s < 0 else 0
        if i >= 19:  # 볼린저 밴드의 폭
            m = (S[9, i + 1] - S[9, i - 19]) / 20
            wide[i] = 4 * np.sqrt(max(0., (S[10, i + 1] - S[10, i - 19]) / 20 - m * m)) / m
        if i >= 20:
            far[i] = C[i] / C[i - 20] - 1
    for i in range(125, n):
        if not keep[i]:
            continue
        x, c = X[i], C[i]
        vol = lambda k, b=0: (S[0, i + 1 - b] - S[0, i + 1 - b - k]) / k
        amt = lambda k, b=0: (S[1, i + 1 - b] - S[1, i + 1 - b - k]) / k
        # 거래대금과 거래량이 그 앞 평균의 몇 배인지, 닷새 동안의 기울기
        x[0], x[1], x[2], x[3], x[4] = np.log(A[i] / amt(20, 1)), np.log(amt(3) / amt(20, 3)), np.log(amt(5) / amt(20, 5)), np.log(amt(5) / amt(60, 5)), np.log(amt(10) / amt(60, 10))
        x[5], x[6], x[7], x[8] = np.log(V[i] / vol(5, 1)), slope(lv, i, 5), slope(la, i, 5), 0
        for j in range(i - 4, i + 1):
            x[8] += V[j] > V[j - 1]
        x[9], x[10] = np.log(max(low(V, i, 3)[0], 1.) / vol(20, 3)), np.log(max(low(V, i, 5)[0], 1.) / vol(20, 5))
        for q, many in ((11, 1.3), (12, 2.)):  # 거래량이 평소(60일 평균, 최근 20일은 빼고)의 1.3배, 2배를 넘은 날이 오늘까지 며칠째인지. 하루쯤 쉰 것은 봐준다
            k = miss = 0
            for j in range(i, max(i - 60, 0), -1):
                if V[j] > many * vol(60, 20):
                    k, miss = k + 1, 0
                else:
                    miss += 1
                    if miss > 1:
                        break
            x[q] = k
        x[13], x[14], x[15] = top(H, i, 5)[0] / low(L, i, 5)[0] - 1, top(r, i, 5)[0], top(r, i, 10)[0]
        x[16], x[17] = c / top(C, i - 1, 20)[0] - 1, c / top(C, i - 1, min(120, i))[0] - 1
        m20 = vol(20)
        for q, k in ((18, 5), (19, 10)):
            x[q] = np.log((S[2, i + 1] - S[2, i + 1 - k] + m20) / (S[3, i + 1] - S[3, i + 1 - k] + m20))
        most = top(V, i, 20)[1]
        x[20], x[21], x[22] = c * vol(10) / amt(10) - 1, c * (S[0, i + 1] - S[0, most]) / (S[1, i + 1] - S[1, most]) - 1, i - most
        x[23], x[24], x[25] = np.log(max((S[4, i + 1] - S[4, i - 4]) / 5, 1e-7)), np.log(max(S[4, i + 1] - S[4, i], 1e-7)), run[i]
        k = 0  # 지금 값의 위아래 15% 안에 며칠째 머무는지
        for j in range(i - 1, max(i - 250, -1), -1):
            if abs(C[j] / c - 1) > .15:
                break
            k += 1
        x[26], x[27], x[28], x[29] = k, 250, 250, 0
        for j in range(i, max(i - 250, -1), -1):  # 하루 10% 넘게 오른 지, 한 달 사이 30% 넘게 오른 지 며칠이 지났는지
            if r[j] >= .10:
                x[27] = i - j
                break
        for j in range(i, max(i - 250, 19), -1):
            if far[j] >= .30:
                x[29] += 1
                if x[28] == 250:
                    x[28] = i - j
        x[30], x[31] = tr[i], np.log(max(tr[i], 1e-4) / max((S[5, i] - S[5, i - 20]) / 20, 1e-4))
        x[32], x[33], x[34] = O[i] / C[i - 1] - 1, c / O[i] - 1, wide[i]
        m = 1e30
        for j in range(max(i - 119, 19), i + 1):
            m = min(m, wide[j])
        x[35], x[36], x[37] = np.log(max(wide[i], 1e-4) / max(m, 1e-4)), (S[5, i + 1] - S[5, i - 19]) / 20, S[11, i + 1] - S[11, i - 9]
        x[38], x[39] = np.log(vol(5) / vol(5, 5)), np.log(amt(5) / amt(5, 5))
        x[40] = (amt(5) > amt(5, 5)) * 1. + (amt(5, 5) > amt(5, 10)) + (amt(5, 10) > amt(5, 15))  # 5일마다 평균 거래대금이 늘어 온 횟수
        x[41], x[42], x[43] = (S[6, i + 1] - S[6, i - 2]) / 3, (S[7, i + 1] - S[7, i - 2]) / (3 * vol(3)), (S[8, i + 1] - S[8, i - 2]) / (3 * vol(3))
        x[44] = np.log(max(top(V, i, 5)[0], 1.) / max(top(V, i - 5, 56)[0], 1.))  # 최근 닷새의 가장 큰 거래량이 그 앞 두 달의 가장 큰 거래량의 몇 배인지
        x[45] = np.log(vol(10) / vol(60, 10)) - np.log(max(top(H, i, 10)[0] / low(L, i, 10)[0] - 1, .01))  # 주가는 제자리인데 거래량만 는 정도
    return X


def part(a):
    """종목 묶음 하나. 신호는 파일로 남기고(신호마다 이어진 자리에), 결과와 자리만 돌려준다"""
    (lo, hi), days = a, json.load(open(f"{W}/ids.json"))["days"]
    g, out, wide = {k: get(k, True) for k in (*RAW, "bad")}, [], int(np.searchsorted(days, "2015-06-15"))
    for j in range(lo, hi):
        s = tape(j, g)
        if s:
            X, Y, keep = history(*(s[k] for k in "DOHLCVAM"), s["bad"], wide, len(days), len(OLDER), len(AFTER))
            X = np.hstack([X, growth(*(s[k] for k in "OHLCVAM"), keep, len(MORE))])
            out.append((X[keep], Y[keep], s["D"][keep].astype(np.int32), np.full(keep.sum(), j, np.int32)))
    X, *rest = (np.concatenate(z) for z in zip(*out))
    np.save(f"{W}/x_{lo}.npy", X.T.copy())
    return f"{W}/x_{lo}.npy", *rest


def signals(pool):
    e = np.linspace(0, get("Close", True).shape[1], 41).astype(int)
    files, Y, d, c = zip(*pool.map(part, list(zip(e[:-1], e[1:])), 1))
    Y, d, c = (np.concatenate(z) for z in (Y, d, c))
    o = np.lexsort((c, d))
    put("d", d[o])
    put("c", c[o])
    X = [np.load(x, mmap_mode="r") for x in files]
    for i, k in enumerate((*OLDER, *MORE)):
        put(f"f_{k}", np.concatenate([x[i] for x in X])[o])
    put("f_lpx", np.log(get("Close", True)[d[o], c[o]]))
    put("f_kq", get("kq", True)[d[o], c[o]].astype(np.float32))
    for i, k in enumerate(AFTER):
        put(f"y_{k}", Y[o, i])
    for x in files:
        os.remove(x)


def near(a):
    """함께 움직이는 종목: 지난 120거래일의 하루하루 등락(시장 평균을 뺀 것)이 가장 비슷한 열 종목이 요즘 얼마나 올랐는지 (KIN).
    여기서는 짝을 5거래일마다, 사이트(flow.pack)는 날마다 다시 찾는다"""
    a, b = a
    d, c, lo, rows_, out = get("d", True), get("c", True), max(0, a - 130), [], []
    C, ch, V, bad = (np.array(get(k, True)[lo:b]) for k in ("Close", "Changes", "Volume", "bad"))
    C, V = C.astype(float), np.nan_to_num(V.astype(np.float32))
    R = np.where((C > 0) & (C - ch > 0), C / (C - ch) - 1, np.nan)
    R, best = np.where(np.abs(R) <= .31, R, np.nan).astype(np.float32), None
    for t in range(a, b):
        ix, k = np.arange(*np.searchsorted(d, (t, t + 1))), t - lo
        if not len(ix):
            continue
        if best is None or t % 5 == 0:
            w = R[k - 119:k + 1]
            ok = np.nonzero((np.isfinite(w).sum(0) >= 100) & ((V[k - 119:k + 1] > 0).sum(0) >= 100) & (bad[k] == 0))[0]
            x = np.nan_to_num(w[:, ok])
            x = np.clip(x - x.mean(1, keepdims=True), -.15, .15)
            x -= x.mean(0)
            x /= np.sqrt((x * x).sum(0)) + 1e-9
            cor = x.T @ x
            np.fill_diagonal(cor, -1)
            best = np.argpartition(-cor, 10, 1)[:, :10]
            how, pos = np.take_along_axis(cor, best, 1), np.full(R.shape[1], -1)
            pos[ok] = np.arange(len(ok))
        r = np.nan_to_num(R[k - 19:k + 1][:, ok])
        raw, r, v = r[-5:], r - r.mean(1, keepdims=True), V[:, ok]
        r1, r5, r20, big, mx = r[-1], r[-5:].sum(0), r.sum(0), (raw >= .10).sum(0), raw.max(0)
        v5 = np.log((v[k - 4:k + 1].mean(0) + 1) / (v[k - 64:k - 4].mean(0) + 1))
        p = pos[c[ix]]
        q, z = p[p >= 0], np.full((len(ix), len(KIN)), np.nan, np.float32)
        m = best[q]
        z[p >= 0] = np.stack([r1[m].mean(1), r5[m].mean(1), r20[m].mean(1), big[m].mean(1), how[q].mean(1), how[q].max(1), v5[m].mean(1), mx[m].max(1), r5[m].mean(1) - r5[q]], 1)
        rows_.append(ix)
        out.append(z)
    return (np.concatenate(rows_), np.concatenate(out)) if out else (np.zeros(0, int), np.zeros((0, len(KIN)), np.float32))


def kin(pool):
    days, Z = list(range(125, get("Close", True).shape[0], 25)), np.full((len(get("d")), len(KIN)), np.nan, np.float32)
    for ix, z in pool.imap_unordered(near, list(zip(days, days[1:] + [get("Close", True).shape[0]])), 1):
        Z[ix] = z
    for i, k in enumerate(KIN):
        put(f"f_{k}", Z[:, i])


class Rows:
    """긴 표: 살펴본 (날, 종목)마다 한 줄. 날 순서, 같은 날은 종목 순서"""

    def __init__(self):
        ids = json.load(open(f"{W}/ids.json"))
        self.days, self.codes, self.names = (np.array(ids[k]) for k in ("days", "codes", "names"))
        self.d, self.c = get("d"), get("c")
        self.start = np.searchsorted(self.d, np.arange(len(self.days) + 1))
        self.year = np.array([int(x[:4]) for x in self.days])[self.d]
        self.buy = get("y_buy") > 0
        self.f, self.y = lambda k: get(f"f_{k}"), lambda k: get(f"y_{k}")

    def span(self, a, b):
        return (self.year >= a) & (self.year <= b)

    def at(self, day):
        return int(np.searchsorted(self.days, day))

    def won(self, k, x):
        """그 뒤 x만큼 오른(0보다 작으면 내린) 적이 있으면 1, 없으면 0. 아직 모르거나 살 수 없던 날은 빈칸"""
        v = self.y(k)
        return np.where(np.isfinite(v) & self.buy, v <= x if x < 0 else v >= x, np.nan).astype(np.float32)

    def mean(self, v, m):
        """날마다 m인 종목의 평균"""
        q, n = m & np.isfinite(v), len(self.days)
        return np.bincount(self.d[q], v[q], n) / np.maximum(np.bincount(self.d[q], minlength=n), 1)


def rows():
    if "rows" not in kept:
        kept["rows"] = Rows()
    return kept["rows"]


def big(cap, amount):
    return (rows().f("lcap") > np.log(cap)) & (rows().f("lamt20") > np.log(amount))


def grown():
    """거래가 며칠째 늘었나 (flow.rising): 사흘 넘게 이어진 5일 증가, 아직 식지 않은 20일 증가"""
    f = rows().f
    return (f("a5_60") > np.log(1.5)) & (f("nv5") >= 3), (f("v20_120") > np.log(1.5)) & (f("a5_60") > np.log(1.2))


def still():
    """주가는 아직 급등하지 않았나 (flow.quiet)"""
    f = rows().f
    return (f("r5") > -.05) & (f("r5") < .10) & (f("max5") < .12) & (f("r20") > -.15) & (f("r20") < .20)


def signal():
    return big(RULE["cap"], RULE["amount"]) & np.logical_or(*grown()) & still()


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


def alike(v):
    """같은 날, 변동성 10단계 x 크기 3단계로 나눈 비슷한 종목의 평균"""
    R = rows()
    if "cell" not in kept:
        rv, rc = (order(R.f(k).astype(float), R.buy, R.start, False) for k in ("vol60", "lcap"))
        ok = R.buy & np.isfinite(rv) & np.isfinite(rc)
        kept["cell"] = ok, np.where(ok, np.minimum((np.nan_to_num(rv) * 10).astype(int), 9) * 3 + np.minimum((np.nan_to_num(rc) * 3).astype(int), 2), 0) + R.d.astype(np.int64) * 30
    ok, cell = kept["cell"]
    q, n = ok & np.isfinite(v), len(R.days) * 30
    return np.where(ok, (np.bincount(cell[q], v[q], n) / np.maximum(np.bincount(cell[q], minlength=n), 1))[cell], np.nan)


# ── 4. 점수와 가능성 배우기 ──────────────────────────────────────────────
def learn(y):
    """y년부터 두 해에 쓸 나무를 그 전 자료로만 배워 그 두 해의 점수를 낸다. y가 LAST 뒤면 사이트에 쓸 나무다"""
    import lightgbm as lgb
    R = rows()
    f, seen, end = R.f, big(3e10, 3e8), R.at(f"{y}-01-01") if y <= LAST else len(R.days)
    aim = sum(R.won(*a) for a in AIM) / len(AIM)
    calm = (f("r5") > -.08) & (f("r5") < .13) & (f("max5") < .14) & (f("r20") < .35)  # 매집 신호보다 조금 넓게 잡은 잔잔한 종목
    fit = np.nonzero(calm & seen & np.isfinite(aim) & (R.year >= 2003) & (R.d % 2 == 0) & (R.d < end - 22))[0]  # 이어진 날은 거의 같은 자료라 이틀에 하루만 쓴다
    d, aim = R.d[fit], aim[fit]
    base = np.clip(np.bincount(d, aim, len(R.days)) / np.maximum(np.bincount(d, minlength=len(R.days)), 1), .002, .6)

    def look(i):
        X = np.empty((len(i), len(NAMES)), np.uint8)
        for j, k in enumerate(NAMES):
            X[:, j] = get(f"q_{k}", True)[i]
            del kept[f"q_{k}"]
        return X
    data = lgb.Dataset(look(fit), aim, init_score=np.log(base / (1 - base))[d], params={"max_bin": 255, "verbose": -1})
    use = {"objective": "cross_entropy", "learning_rate": .05, "num_leaves": 31, "min_data_in_leaf": 1000, "feature_fraction": .3, "bagging_fraction": .6,
           "bagging_freq": 1, "lambda_l2": 10, "num_threads": 2, "verbose": -1}
    trees = [lgb.train(use | {"seed": s}, data, 200) for s in range(3)]
    test = np.nonzero(seen & (R.span(y, y + 1) if y <= LAST else R.d == R.d.max()))[0]
    p = np.mean([t.predict(look(test), num_threads=2, raw_score=True) for t in trees], 0)
    return y, test, p, [table(t.model_to_string()) for t in trees] if y > LAST else None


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


def even(v):
    """그날 살핀 종목 안에서 평균 0, 표준편차 1로"""
    R, q = rows(), np.isfinite(v)
    m = R.mean(v.astype(float), q)[R.d]
    return (v - m) / np.sqrt(R.mean((v - m) ** 2, q))[R.d]


def walk(pool):
    """두 해마다 새로 배운 점수와 사이트에 쓸 나무"""
    R = rows()
    out = np.full(len(R.d), np.nan)
    for y, i, p, trees in pool.imap_unordered(learn, [LAST + 1, *reversed(range(WALK, LAST + 1, 2))], 1):
        if trees:
            with open(f"{W}/trees.json", "w") as f:
                json.dump({"trees": trees, "day": int(R.d[i[0]]), "code": R.c[i].tolist(), "raw": p.tolist()}, f)
        else:
            out[i] = p
    put("score", even(out).astype(np.float32))


def mood():
    """시장이 요즘 얼마나 들썩이는지: 하루에 움직이는 폭의 평균(로그)과, 한 달 사이 30% 넘게 오른 종목의 비율(로그). 날마다 하나씩"""
    R, m = rows(), big(RULE["cap"], RULE["amount"])
    return np.log(np.maximum(R.mean(R.f("atr20"), m), 1e-4)), np.log(R.mean((R.f("r20") >= .3) * 1., m) + .01)


def logit(X, hit, n=1.):
    """로지스틱 회귀. hit: 급등한 수, n: 모두 몇"""
    b = np.zeros(X.shape[1])
    for _ in range(25):
        p = 1 / (1 + np.exp(-X @ b))
        b += np.linalg.solve(X.T @ (X * (n * p * (1 - p))[:, None]) + 1e-3 * np.eye(len(b)), X.T @ (hit - n * p))
    return b


def chance():
    """해마다 그 전 자료로만 맞춘 급등 가능성과 그날의 기준선(%), 사이트에 쓸 식(매집 신호 종목, 아무 종목)"""
    R, s, (a, b) = rows(), get("score"), mood()
    hit, use, hot = R.won("up20", RULE["goal"]), signal() & np.isfinite(s), big(RULE["cap"], RULE["amount"]) & (R.year >= 2003)
    know, days = np.nonzero(use & np.isfinite(hit))[0], np.column_stack([np.ones(len(a)), a, b])
    n, k = (np.bincount(R.d[q], w, len(a)) for q in [hot & np.isfinite(hit)] for w in (None, hit[q]))
    X, odds = lambda i: np.column_stack([np.ones(len(i)), s[i], a[R.d[i]], b[R.d[i]]]), lambda x: 1 / (1 + np.exp(-x))
    P, usual = np.full(len(s), np.nan), np.full(len(a), np.nan)
    for y in range(OLD[0], LAST + 1):
        lo, hi = R.at(f"{y}-01-01"), R.at(f"{y}-12-32")
        i, old, t = np.nonzero(use & (R.year == y))[0], know[R.d[know] < lo - 22], np.nonzero(n[:lo - 22])[0]
        P[i] = 100 * odds(X(i) @ logit(X(old), hit[old]))
        usual[lo:hi] = 100 * odds(days[lo:hi] @ logit(days[t], k[t], n[t]))
    brief, t = lambda v: [round(float(x), 4) for x in v], np.nonzero(n)[0]
    return P, np.maximum(RULE["line"], np.floor(RULE["edge"] * usual + .5)), {"chance": brief(logit(X(know), hit[know])), "usual": brief(logit(days[t], k[t], n[t]))}


# ── 5. 결과 ────────────────────────────────────────────────────────
def once(P, listed, a, b):
    """a일부터 b일 앞까지의 목록을 사이트의 기록(flow.advance)처럼 센다. 한 종목은 20거래일 동안 한 번만. 줄 번호를 돌려준다"""
    R = rows()
    i = np.nonzero(listed & (R.d >= a) & (R.d < b))[0]
    i, seen, out = i[np.lexsort((-P[i], R.d[i]))], {}, []
    for k, t, c in zip(i, R.d[i], R.c[i]):
        if t - seen.get(c, -99) >= RULE["span"]:
            seen[c] = t
            out.append(k)
    return np.array(out)


def follow(k, p, end):
    """목록에 오른 종목의 end일까지의 결과 (flow.follow와 같다)"""
    R = rows()
    t, c = int(R.d[k]), int(R.c[k])
    O, H, C = (get(x, True)[t + 1:min(t + RULE["span"], end) + 1, c] for x in ("aO", "aH", "aC"))
    run, d = {"c": str(R.codes[c]), "name": str(R.names[c]), "d": str(R.days[t]), "p": np.floor(10 * p) / 10, "n": min(end - t, RULE["span"])}, np.nonzero(O > 0)[0]
    if len(d):
        high = H[d] / O[d[0]] - 1
        run |= {"hi": round(100 * float(high.max()), 1), "now": round(100 * float(C[d[-1]] / O[d[0]] - 1), 1), "hit": next((int(x) + 1 for x, h in zip(d, high) if h >= RULE["goal"]), None)}
    return run


def report(model, P, line):
    """과거 결과 → flow.json (화면에 나오는 숫자)"""
    R, f, r1 = rows(), rows().f, lambda x: round(float(x), 1)
    hit, drop, hot, calm, (five, twenty) = R.won("up20", RULE["goal"]), R.won("dn20", -.15), big(RULE["cap"], RULE["amount"]), still(), grown()
    like, know, listed, sign = alike(hit), np.isfinite(hit), P >= line[R.d], signal()
    rate = lambda v, m: r1(100 * np.nanmean(v[m & know]))
    out = {"made": str(dt.date.today())}
    for key, span in (("old", OLD), ("new", NEW)):
        al = R.span(*span) & know
        days, won = len(np.unique(R.d[al])), al & listed & (hit > 0)
        per, run = lambda m: r1((al & m).sum() / days), once(P, listed, R.at(f"{span[0]}-01-01"), R.at(f"{span[1]}-12-32"))
        out[key] = {"span": list(span), "all": rate(hit, al & hot), "sign": rate(hit, al & sign), "hit": rate(hit, al & listed), "like": rate(like, al & listed), "guess": r1(P[al & listed].mean()), "plain": rate(hit, al & (P >= RULE["line"])),
                    "once": r1(100 * np.nanmean(hit[run])), "signs": per(sign), "perday": per(listed),
                    "bands": [[a, b, rate(hit, al & m), per(m)] for a, b in ((0, 5), (5, 10), (10, 15), (15, 20), (20, 25), (25, 100)) for m in [sign & (P >= a) & (P < b)]],
                    "reach": [[x, *(rate(R.won("up20" if x > 0 else "dn20", x / 100), al & m) for m in (listed, hot))] for x in (10, 20, 30, 50, -15)],
                    "half": int(np.median(R.y("hit")[won])), "after": r1(100 * np.median(R.y("end20")[won])), "back": r1(100 * (R.y("end20")[won] < 0).mean()),
                    "drop": rate(drop, al & listed), "dropAll": rate(drop, al & hot),
                    "find": [rate(hit, al & hot & calm & m) for m in (
                        (f("a5_60") < np.log(1.2)) & (f("v20_120") < np.log(1.2)), (f("a5_60") > np.log(1.5)) & (f("nv5") <= 2), five, twenty,
                        (f("v20_120") > np.log(1.5)) & (f("a5_60") < 0), (five | twenty) & (f("box20") < .10), (five | twenty) & (f("box20") > .25))]}
    out["years"] = [[y, r1((m & listed).sum() / len(np.unique(R.d[m]))), rate(hit, m & listed), rate(hit, m & hot), rate(like, m & listed)] for y in range(OLD[0], LAST + 1) for m in [know & (R.year == y)]]
    # 사이트가 목록을 내보내기 전의 석 달: 결과가 다 나온 것과, 아직 지켜보는 것(사이트가 이어서 잰다)
    begin = R.at(START)
    run = [follow(k, P[k], begin - 1) for k in once(P, listed, begin - 100, begin) if R.d[k] >= begin - 80]
    out["recent"], out["open"] = ([x for x in run if (x["n"] >= RULE["span"]) == y] for y in (True, False))
    out["recentAll"], out["share"] = rate(hit, hot & (R.d >= begin - 80) & (R.d < begin - RULE["span"])), share(model)
    write("flow.json", out)
    return out


def write(name, data):
    with open(os.path.join(HERE, name), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))


def share(model):
    """주제마다 매집 신호 종목의 점수를 움직인 정도 (%). 사이트의 계산(flow.score)으로 마지막 해의 여섯 날을 나눠 본다"""
    R, tot, sign = rows(), np.zeros(len(THEMES)), signal()
    for t in (len(R.days) - k for k in (3, 20, 60, 100, 150, 200)):
        i = np.arange(R.start[t], R.start[t + 1])
        X = np.stack([get(f"q_{k}", True)[i] for k in NAMES], 1).tolist()
        tot += np.abs(np.array(flow.score(X, model)[1])[sign[i]]).mean(0)
    return dict(zip(THEMES, (round(100 * x / tot.sum(), 1) for x in tot)))


def same(model, last, n=300):
    """사이트의 계산(flow.measure, rising, quiet, place, score)이 여기서 배울 때 쓴 계산과 같은지"""
    R, g, worst = rows(), {k: get(k, True) for k in (*RAW, "bad")}, {}
    sign, hot = signal(), big(RULE["cap"], RULE["amount"])
    for i in np.random.default_rng(0).choice(np.nonzero(R.span(2017, LAST))[0], n, False):  # 가격제한폭이 바뀐 2015년이 1년치 신호에 걸리는 날은 상한가를 세는 기준이 달라 뺀다
        s = tape(R.c[i], g)
        live = flow.measure({k: s[k].tolist() for k in "OHLCVAM"} | {"K": s["D"].tolist()}, int(np.searchsorted(s["D"], R.d[i])) + 1)
        for k in (*OLDER, *MORE):
            a, b = live[k], float(R.f(k)[i])
            gap = float(a is not None and np.isfinite(b)) if a is None or not np.isfinite(b) else abs(a - b) / max(1, abs(b))
            worst[k] = max(worst.get(k, 0), gap if (a is None) == (not np.isfinite(b)) else 9)
        worst["매집 신호"] = max(worst.get("매집 신호", 0), float((flow.rising(live) and flow.quiet(live) and hot[i]) != sign[i]))
    bad, q = {k: v for k, v in worst.items() if v > 1e-3}, slice(R.start[last["day"]], R.start[last["day"] + 1])
    far = max(abs(x - y) for k in NAMES for x, y in zip(flow.place([None if not np.isfinite(x) else float(x) for x in R.f(k)[q]]), get(f"q_{k}")[q].tolist()))
    z, raw = flow.score(np.stack([get(f"q_{k}")[q] for k in NAMES], 1).tolist(), model)[0], np.array(last["raw"])
    off = np.abs(np.array(z) - (raw - raw.mean()) / raw.std()).max() if last["code"] == R.c[q].tolist() else 9
    print(f"사이트 계산과 견줌: 신호 {n}건의 가장 큰 차이 {max(worst.values()):.1e}", "다른 신호 " + str(bad) if bad else "", f"순위 차이 {far}, 점수 차이 {off:.1e}", flush=True)
    if bad or far or off > 1e-3:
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


def main(folder, work, fill=False):
    global W
    W, t0 = work, time.time()
    os.makedirs(W, exist_ok=True)
    say = lambda x: print(f"{time.time() - t0:5.0f}초 {x}", flush=True)
    steps = ((["aC"], "자료", lambda p: grid(folder, p), 4), (["y_hit"], "신호와 결과", signals, 4), ([f"f_{KIN[-1]}"], "함께 움직이는 종목", kin, 4),
             ([f"q_{k}" for k in NAMES], "순위", lambda p: p.map(place, NAMES, 1), 4), (["score"], "두 해마다 새로 배운 점수", walk, 2))
    for files, title, step, n in steps:
        if not all(map(done, files)):
            with Pool(n) as pool:  # 단계마다 새로 시작해 메모리를 비운다
                step(pool)
            kept.clear()
        say(title)
    P, line, number = chance()
    last = json.load(open(f"{W}/trees.json"))
    model = {"rule": RULE, **number, "names": NAMES, "themes": THEMES, "groups": {"surge": last["trees"]}}
    write("flow_model.json", model)
    say("사이트에 쓸 점수")
    same(model, last)
    out = report(model, P, line)
    say("결과 " + json.dumps({k: {q: v for q, v in out[k].items() if q not in ("reach", "bands", "find")} for k in ("old", "new")}))
    if fill:
        seed(folder)
        say("지난 시세")


if __name__ == "__main__":
    main(*sys.argv[1:3], "--seed" in sys.argv)
