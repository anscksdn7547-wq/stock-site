#!/usr/bin/env python3
"""KRX 전 종목 일별 시세를 받아 site/data.json 으로 정리합니다. (추가 설치 불필요)

출처: github.com/FinanceData/fdr_krx_data_cache (KRX 데이터)
장이 끝났는데 출처가 아직 마감 시세를 올리지 않았으면 KRX(data.krx.co.kr)에서 종가를 직접 받습니다.
"""
import csv
import datetime as dt
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import flow
import low
import picks

RAW = "https://raw.githubusercontent.com/FinanceData/fdr_krx_data_cache/{}/data/"
BASE = RAW.format("master")
KRX = "https://data.krx.co.kr/comm/bldAttendant/getJsonData.cmd"
FEED = "https://github.com/FinanceData/fdr_krx_data_cache/commits/master.atom"
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
KRX_INDEX = os.path.join(CACHE, "index.json")
OUT = os.path.join(HERE, "site", "data.json")
FIRST_DAY = "2026-03-06"  # 출처에 전 종목 시세가 존재하는 첫 거래일
MAX_DAYS = 260            # 최대 약 1년치 유지 (추세 후보찾기와 세력찾기에 251일이 필요)
LONG_DAYS = 400           # 저점돌파 찾기는 240일선이 늘어선 순서를 몇 달 거슬러 보므로 더 긴 시세를 따로 넘긴다
SPLIT = 0.35                # 가격제한폭(30%)을 넘는 차이는 액면분할 등으로 본다
KRX_READY = dt.time(16, 0)     # KRX 통계에 종가(15:30)가 반영되었다고 보는 시각
SOURCE_READY = dt.time(16, 20)  # 출처가 이 시각 이후에 갱신되었으면 종가가 담긴 것으로 본다
KST = dt.timezone(dt.timedelta(hours=9))


def download(path):
    """파일 내용을 돌려준다. 출처에 없는 파일이면 None, 그 밖의 오류는 그대로 올린다."""
    for attempt in range(3):
        try:
            with urllib.request.urlopen(BASE + path, timeout=30) as r:
                return r.read().decode("utf-8-sig")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if attempt == 2:
                raise
        except OSError:
            if attempt == 2:
                raise


def rows(text):
    return list(csv.DictReader(io.StringIO(text)))


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return 0.0


def load_index(symbol, years):
    """{날짜: (시가, 종가)}"""
    out = {}
    for y in years:
        text = download(f"index/year_{symbol}/{y}.csv")
        for r in rows(text) if text else []:
            if num(r["Close"]) > 0:
                out[r["Date"][:10]] = (num(r["Open"]), num(r["Close"]))
    return out


def is_final(path, day):
    """거래일로부터 이틀 이상 지나 저장한 파일만 확정치로 보고 다시 받지 않는다."""
    if not os.path.exists(path):
        return False
    saved = dt.datetime.fromtimestamp(os.path.getmtime(path), KST).date()
    return saved >= dt.date.fromisoformat(day) + dt.timedelta(days=2)


def source_commit():
    """출처의 마지막 갱신 (시각(KST), 커밋). 알 수 없으면 (None, "master")."""
    try:
        with urllib.request.urlopen(FEED, timeout=15) as r:
            text = r.read().decode()
        at = re.search(r"<updated>([^<]+)</updated>", text).group(1)
        sha = re.search(r"Commit/([0-9a-f]{40})", text)
        return (dt.datetime.fromisoformat(at.replace("Z", "+00:00")).astimezone(KST),
                sha.group(1) if sha else "master")
    except (OSError, AttributeError, ValueError):
        return None, "master"


def moment(day, t):
    return dt.datetime.combine(dt.date.fromisoformat(day), t, KST)


def last_close_weekday(now):
    """이미 장이 끝난 가장 최근 평일. 휴장일 여부는 KRX 응답이나 출처로 따로 판단한다."""
    d = now.date() if now.time() >= KRX_READY else now.date() - dt.timedelta(days=1)
    while d.weekday() >= 5:
        d -= dt.timedelta(days=1)
    return str(d)


def krx(bld, **params):
    """KRX 통계 조회. 대량 조회는 차단되므로 하루 몇 번만, 간격을 두고 부른다."""
    body = urllib.parse.urlencode({"bld": "dbms/MDC/STAT/standard/" + bld, "share": "1", "money": "1",
                                   "csvxls_isNo": "false", **params}).encode()
    req = urllib.request.Request(KRX, body, {
        "User-Agent": "Mozilla/5.0 (compatible; daily-close-updater)",
        "Referer": "https://data.krx.co.kr/contents/MDC/MDI/outerLoader/index.cmd",
    })
    for wait in (5, 20, None):  # 가끔 오류 화면이 온다. 잠시 쉬었다가 두 번까지 다시 묻는다
        try:
            with urllib.request.urlopen(req, timeout=40) as r:
                text = r.read().decode("utf-8", "replace")
            time.sleep(1)
            return json.loads(text)
        except ValueError:
            why = "시세 대신 다른 응답: " + " ".join(text.split())[:80]
        except OSError as e:
            why = str(e)
        if wait:
            time.sleep(wait)
    raise RuntimeError(f"{bld} {why}")


def krx_indexes(until):
    """until까지 최근 2주의 {날짜: (시가, 종가)} (코스피, 코스닥, 코스피200)"""
    start = dt.date.fromisoformat(until) - dt.timedelta(days=14)
    out = []
    for market, kind in (("1", "001"), ("2", "001"), ("1", "028")):
        try:
            j = krx("MDCSTAT00301", indIdx=market, indIdx2=kind, strtDd=f"{start:%Y%m%d}", endDd=until.replace("-", ""))
        except RuntimeError:
            if kind != "028":  # 코스피200 지수는 없어도 코스피로 대신 계산한다
                raise
            j = {}
        vals = {r["TRD_DD"].replace("/", "-"): tuple(num((r.get(k) or "").replace(",", "")) for k in ("OPNPRC_IDX", "CLSPRC_IDX")) for r in j.get("output", [])}
        out.append({d: v for d, v in vals.items() if v[1] > 0})
    if not out[0] or out[0].keys() != out[1].keys():
        raise RuntimeError("KRX 지수 응답이 비어 있거나 두 시장의 날짜가 다릅니다.")
    return out


KRX_COLS = {"ISU_SRT_CD": "Code", "ISU_ABBRV": "Name", "MKT_ID": "MarketId", "SECT_TP_NM": "Dept", "TDD_CLSPRC": "Close",
            "CMPPREVDD_PRC": "Changes", "FLUC_RT": "ChagesRatio", "TDD_OPNPRC": "Open", "TDD_HGPRC": "High", "TDD_LWPRC": "Low",
            "ACC_TRDVOL": "Volume",
            "ACC_TRDVAL": "Amount", "MKTCAP": "Marcap"}


def final_path(day):
    return os.path.join(CACHE, day + ".final.csv")


def final_rows(day):
    """KRX에서 받아 저장해 둔 확정 시세. 예전 형식으로 저장돼 빠진 칸이 있으면 없는 것으로 본다"""
    if os.path.exists(final_path(day)):
        with open(final_path(day), encoding="utf-8") as f:
            r = rows(f.read())
        if r and set(KRX_COLS.values()) <= r[0].keys():
            return r
    return None


def krx_day(day):
    """KRX에서 받은 그날의 확정 시세를 저장한다."""
    j = krx("MDCSTAT01501", mktId="ALL", trdDd=day.replace("-", ""))
    out = [{new: (r.get(old) or "").replace(",", "") if new not in ("Name", "Dept") else r.get(old) or ""
            for old, new in KRX_COLS.items()} for r in j.get("OutBlock_1", [])]
    if sum(num(r["Close"]) > 0 and num(r["High"]) >= num(r["Low"]) > 0 for r in out) < 1000:
        raise RuntimeError(f"KRX의 {day} 종목 시세가 비어 있습니다.")
    with open(final_path(day) + ".tmp", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(KRX_COLS.values()))
        w.writeheader()
        w.writerows(out)
    os.replace(final_path(day) + ".tmp", final_path(day))


def priced(rs):
    """가격이 들어 있는 자료인지. 휴장일이나 개장 전에 만든 파일은 가격이 비어 있다"""
    return bool(rs) and sum(num(r["Close"]) > 0 for r in rs) >= 1000


def saved_index():
    """KRX에서 받아 둔 지수. until: KRX가 이날까지 답했다는 뜻이고, 그때까지 지수가 없는 평일은 휴장일이다"""
    try:
        with open(KRX_INDEX, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"until": "", "rows": [{}, {}, {}]}


def confirm_close(now, src, indexes, force=False):
    """마감 시세를 확정한다. 어느 날까지 확정됐는지와 KRX에서 직접 받은 날을 돌려준다.

    출처가 아직 갱신되지 않았거나 그날의 지수·종목 시세가 빠져 있으면 KRX에 묻는다. 받은 지수는 저장해 두고 같은 날을 다시 묻지 않는다.
    """
    target, saved, fresh = last_close_weekday(now), saved_index(), [{}, {}, {}]

    def merge(new):
        for old, rows_ in zip(indexes, new):
            old.update(rows_)

    def ready(day):
        return not force and src and src >= moment(day, SOURCE_READY)
    merge(saved["rows"])
    try:
        if force or saved["until"] < target and not (ready(target) and all(target in x for x in indexes)):
            fresh = krx_indexes(target)
        day = max(d for d in (*indexes[0], *fresh[0]) if d <= target)  # target이 휴장일이면 그 직전 거래일
        direct = None
        if not (ready(day) and priced(load_day(day, None))):
            if not final_rows(day):
                krx_day(day)
            direct = day
        if fresh[0]:
            print(f"KRX 지수 {day} (시가, 종가): 코스피 {fresh[0][day]}, 코스닥 {fresh[1][day]}, 코스피200 {fresh[2].get(day)}")
            # 마감 직후에는 아직 안 올라온 것일 수도 있어, 휴장일이라는 답은 저녁 6시가 지나야 믿는다
            sure = day in fresh[2] and (day == target or now >= moment(target, dt.time(18)))
            with open(KRX_INDEX + ".tmp", "w", encoding="utf-8") as f:
                json.dump({"until": target if sure else saved["until"], "rows": [a | b for a, b in zip(saved["rows"], fresh)]}, f)
            os.replace(KRX_INDEX + ".tmp", KRX_INDEX)
            merge(fresh)
        return target, direct
    except (OSError, RuntimeError, KeyError, ValueError) as e:
        print(f"KRX 직접 조회 실패: {e}", file=sys.stderr)
        return "", None


def load_day(day, next_day):
    """거래일 시세. 그날 파일이 없으면 다음 거래일 전의 휴장일 파일(직전 거래일 값)을 쓴다."""
    final = final_rows(day)
    if final:
        return final
    cached = os.path.join(CACHE, day + ".csv")
    if is_final(cached, day):
        with open(cached, encoding="utf-8") as f:
            return rows(f.read())
    d = dt.date.fromisoformat(day)
    end = dt.date.fromisoformat(next_day) if next_day else d + dt.timedelta(days=1)
    while d < end:
        text = download(f"listing/krx/{d}.csv")
        if text:
            with open(cached + ".tmp", "w", encoding="utf-8") as f:
                f.write(text)
            os.replace(cached + ".tmp", cached)
            return rows(text)
        d += dt.timedelta(days=1)
    return None


def load_desc(days):
    for day in reversed(days[-10:]):
        text = download(f"listing/desc/{day}.csv")
        if text:
            return {r["Code"]: r for r in rows(text)}
    return {}


def base_price(r):
    """그날의 기준가 = 종가 - 전일대비 = (권리락 등이 없으면) 전 거래일의 확정 종가."""
    return num(r["Close"]) - num(r["Changes"])


def restore_closes(days, loaded):
    """출처에는 장중에 수집된 채 확정되지 않은 날과 빠진 날이 있다. 다음 거래일의 기준가로 복원한다.

    돌려주는 값: ({종목: 종가} 목록, 장중에 수집된 날의 집합, 복원한 누락일 목록)
    """
    closes = [{c: num(r["Close"]) for c, r in d.items() if num(r["Close"]) > 0} if d else None for d in loaded]
    partial, restored = set(), []
    for i in range(len(days) - 1):
        nxt = loaded[i + 1]
        if not nxt:
            continue
        base = {c: base_price(r) for c, r in nxt.items() if num(r["Close"]) > 0 and base_price(r) > 0}
        if closes[i] is None:
            closes[i] = base
            restored.append(days[i])
            continue
        common = [c for c in base if c in closes[i] and num(nxt[c]["Volume"]) > 0]
        off = sum(abs(base[c] / closes[i][c] - 1) > 0.0005 for c in common)
        # 정상적인 날에는 권리락 종목 몇 개만 어긋난다. 여러 종목이 한꺼번에 어긋나면 장중 수집분.
        if common and off / len(common) > 0.1:
            partial.add(days[i])
            for c in common:
                if abs(base[c] / closes[i][c] - 1) <= SPLIT:
                    closes[i][c] = base[c]
    return closes, partial, restored


def adjust(points, loose=frozenset()):
    """액면분할·증자 등으로 기준가가 바뀐 날을 찾아 과거 종가를 현재 기준으로 환산.

    points: [(종가, 기준가 또는 None) 또는 None]
    loose: 종가를 복원한 위치. 작은 차이는 기준가 변경으로 보지 않는다.
    """
    out = [None] * len(points)
    factor, base = 1.0, None
    for i in range(len(points) - 1, -1, -1):
        if points[i] is None:
            base = None
            continue
        close, own_base = points[i]
        if base and abs(base / close - 1) > (SPLIT if i in loose else 0.005):
            factor *= base / close
        out[i] = close * factor
        base = own_base
    return [None if v is None else (round(v) if v >= 1000 else round(v, 2)) for v in out]


def build():
    os.makedirs(CACHE, exist_ok=True)
    global BASE
    now = dt.datetime.now(KST)
    today = now.date()
    src, ref = source_commit()
    BASE = RAW.format(ref)  # 한 번의 갱신은 같은 시점의 파일만 사용
    years = range(max(int(FIRST_DAY[:4]), today.year - 2), today.year + 1)  # 새해 초에는 지난해만으로 1년치가 안 된다
    index = {k: load_index(s, years) for k, s in (("kospi", "ks11"), ("kosdaq", "kq11"), ("ks200", "ks200"))}
    kospi, kosdaq = index["kospi"], index["kosdaq"]
    force = os.environ.get("FORCE_KRX") == "1"  # 시험용: 원본 자료가 있어도 KRX에서 받는다
    settled, direct = confirm_close(now, src, list(index.values()), force)
    if force and not settled:
        settled, direct = confirm_close(now, src, list(index.values()))
    days = sorted(d for d in kospi if d in kosdaq and d >= FIRST_DAY)[-LONG_DAYS:]
    if not days:
        raise RuntimeError("지수 데이터를 받지 못했습니다.")
    since = days[-MAX_DAYS:][0]  # 화면과 앞의 두 후보찾기는 이날부터 쓴다

    nexts = days[1:] + [None]
    with ThreadPoolExecutor(8) as ex:
        loaded = list(ex.map(lambda a: load_day(*a), zip(days, nexts)))
    # 가격이 비어 있는 파일은 받지 못한 날과 똑같이 다룬다 (예: 2026-12-03)
    loaded = [rs if priced(rs) else None for rs in loaded]
    if not loaded[-1]:  # 오늘 지수만 먼저 올라온 경우
        days, loaded = days[:-1], loaded[:-1]
    daily = [{r["Code"]: r for r in rs} if rs else None for rs in loaded]
    closes, partial, restored = restore_closes(days, daily)
    missing = [d for d, c in zip(days, closes) if c is None and d >= since]
    keep = [i for i, c in enumerate(closes) if c is not None]
    days, daily, closes = ([x[i] for i in keep] for x in (days, daily, closes))
    long = None
    if days[0] < since:
        long = {"dates": days, "partial": sorted(partial), "restored": restored}, daily
        k = next(i for i, d in enumerate(days) if d >= since)
        days, daily, closes = days[k:], daily[k:], closes[k:]
        partial, restored = {d for d in partial if d >= since}, [d for d in restored if d >= since]
    loose = {i for i, d in enumerate(days) if d in partial or d in restored}
    # 거래량 평균은 하루치가 온전한 날만 사용
    full = [d for d, day in zip(daily[:-1], days) if d and day not in partial][-20:]
    desc = load_desc(days)

    industries, stocks = {}, []
    for code, r in daily[-1].items():
        if r["MarketId"] not in ("STK", "KSQ") or num(r["Close"]) <= 0:
            continue
        pts = [
            (c[code], base_price(d[code]) if d and code in d else None) if c.get(code) else None
            for c, d in zip(closes, daily)
        ]
        prev = [d[code] for d in full if code in d]
        avg_vol = sum(num(h["Volume"]) for h in prev) / len(prev) if prev else 0
        avg_amt = sum(num(h["Amount"]) for h in prev) / len(prev) if prev else 0
        info = desc.get(code, {})
        dept = r.get("Dept") or ""
        name = r["Name"]
        vol = num(r["Volume"])
        flags = (
            (1 if "관리종목" in dept or "투자주의환기" in dept else 0)
            | (2 if "SPAC" in dept or "스팩" in name else 0)
            | (4 if code[-1] != "0" else 0)            # 우선주
            | (8 if vol == 0 and num(r["Open"]) == 0 else 0)  # 거래정지(당일 거래 없음)
        )
        # 우선주는 업종 정보가 없어 보통주(끝자리 0)의 업종을 따른다
        ind = info.get("Industry") or desc.get(code[:5] + "0", {}).get("Industry") or "미분류"
        stocks.append([
            code, name, 0 if r["MarketId"] == "STK" else 1,
            industries.setdefault(ind, len(industries)), flags,
            int(num(r["Close"])), num(r["ChagesRatio"]), int(vol), round(num(r["Amount"]) / 1e8, 2),
            round(num(r["Marcap"]) / 1e8), round(avg_amt / 1e8, 2),
            round(vol / avg_vol, 2) if avg_vol else None,
            info.get("Products") or "", (info.get("ListingDate") or "")[:10], adjust(pts, loose),
        ])
    if len(stocks) < 1000:
        raise RuntimeError(f"종목 수가 비정상적으로 적습니다: {len(stocks)}")

    provisional = not (days[-1] <= settled or (src and src >= moment(days[-1], SOURCE_READY)))
    data = {
        "updated": now.strftime("%Y-%m-%d %H:%M"),
        "source_time": src.strftime("%Y-%m-%d %H:%M") if src else None,
        "provisional": provisional, "settled": settled, "direct": direct,
        "dates": days, "missing": missing, "partial": sorted(partial), "restored": restored,
        "kospi": [kospi[d][1] for d in days], "kosdaq": [kosdaq[d][1] for d in days],
        "industries": list(industries), "stocks": stocks,
    }
    with open(OUT + ".tmp", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(OUT + ".tmp", OUT)
    chosen = found = fresh = None  # 세 후보찾기가 어느 날 종가로 계산됐는지. 감시 작업(ensure_close.py)이 확인한다
    try:
        chosen = picks.update(data, daily, index)
    except Exception as e:  # 후보 계산이 실패해도 시세는 갱신한다
        print(f"::warning::추세 후보찾기 갱신 실패: {type(e).__name__} {e}", file=sys.stderr)
    try:
        found = flow.update(data, daily, index)
    except Exception as e:
        print(f"::warning::세력찾기 갱신 실패: {type(e).__name__} {e}", file=sys.stderr)
    try:
        fresh = low.update(data, daily, index, long)
    except Exception as e:
        print(f"::warning::저점돌파 찾기 갱신 실패: {type(e).__name__} {e}", file=sys.stderr)
    with open(os.path.join(HERE, "site", "version.json"), "w", encoding="utf-8") as f:
        json.dump({k: data[k] for k in ("updated", "settled", "provisional", "direct")} | {"last": days[-1], "picks": chosen, "flow": found, "low": fresh}, f)
    return data


if __name__ == "__main__":
    try:
        d = build()
    except Exception as e:
        sys.exit(f"갱신 실패: {e}")
    print(f"완료: {len(d['stocks'])}종목, {d['dates'][0]} ~ {d['dates'][-1]} ({len(d['dates'])}거래일)"
          + (", 장중 잠정치" if d["provisional"] else ", 종가 확정") + (f" (KRX 직접 조회 {d['direct']})" if d["direct"] else "")
          + (f", 누락일 {d['missing']}" if d["missing"] else ""))
