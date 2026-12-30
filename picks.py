"""후보 찾기: 정해 둔 네 가지 방식으로 매일 20종목을 뽑고, 그 뒤 지수를 이겼는지 기록합니다.

- 뽑는 날(t)의 종가까지만 보고 고르고, 다음 거래일 종가에 사서 20거래일 뒤 종가에 판 것으로 잰다.
- record/record.json: 한 번 남긴 날의 후보는 바꾸지 않는다. (배포할 때 records 브랜치에 커밋)
- site/picks.json: 화면에 보여줄 요약
"""
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RECORD = os.path.join(HERE, "record", "record.json")
OUT = os.path.join(HERE, "site", "picks.json")
LOOK, HOLD, TOP = 60, 20, 20   # 살펴보는 기간, 보유 기간(거래일), 뽑는 수
MIN_CAP, MIN_AMT = 1e11, 1e9   # 시가총액 1,000억 원, 당일 거래대금 10억 원 이상
METHODS = {
    "calm": lambda f: -f["vol"],     # 지수와의 하루 차이가 작은 종목
    "steady": lambda f: (f["win"], f["e60"]),  # 지수를 이긴 날이 많은 종목
    "strong": lambda f: f["e60"],    # 3개월 지수 대비가 큰 종목
    "rebound": lambda f: -f["e5"],   # 최근 1주 지수보다 약했던 종목
}


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return 0.0


def features(data, snap, t):
    """t일 종가까지의 정보만으로 만든 {종목: 지표}. snap은 그 무렵의 시가총액·거래대금·소속부."""
    out = {}
    for s in data["stocks"]:
        c, b, r = s[14], data["kosdaq" if s[2] else "kospi"], snap.get(s[0])
        if s[4] & 6 or not r or num(r["Marcap"]) < MIN_CAP or num(r["Amount"]) < MIN_AMT:
            continue
        dept = r.get("Dept") or ""
        if "관리종목" in dept or "투자주의환기" in dept or t < LOOK or not all(c[t - LOOK:t + 1]):
            continue
        x = [(c[i] / c[i - 1] - b[i] / b[i - 1]) * 100 for i in range(t - LOOK + 1, t + 1)]
        out[s[0]] = {
            "e5": (c[t] / c[t - 5] - b[t] / b[t - 5]) * 100, "e60": (c[t] / c[t - LOOK] - b[t] / b[t - LOOK]) * 100,
            "win": sum(v > 0 for v in x), "vol": st.pstdev(x),
        }
    return out


def choose(feats):
    order = sorted(feats)  # 값이 같을 때도 언제나 같은 결과가 나오도록
    return {k: sorted(order, key=lambda c: f(feats[c]), reverse=True)[:TOP] for k, f in METHODS.items()}


def outcome(s, data, t):
    """t일에 뽑은 종목의 지금까지(최대 HOLD일) 지수 대비. 아직 살 수 없었으면 None."""
    c, b, e = s[14], data["kosdaq" if s[2] else "kospi"], t + 1
    end = min(e + HOLD, len(c) - 1)
    if end <= e or not c[e]:
        return None
    j = next(i for i in range(end, e - 1, -1) if c[i])  # 거래가 끊겼으면 마지막 가격
    return round((c[j] / c[e] - b[end] / b[e]) * 100, 3)


def score(vals):
    v = [x for x in vals if x is not None]
    return [round(st.mean(v), 2), round(sum(x > 0 for x in v) / len(v) * 100)] if v else None


def backtest(data, daily):
    """기록을 시작하기 전 기간의 모의 시험. 겹치지 않게 HOLD일마다 한 번씩 뽑는다."""
    days, by = data["dates"], {s[0]: s for s in data["stocks"]}
    odd = set(data["partial"]) | set(data["restored"])
    out = []
    for t in range(LOOK, len(days) - HOLD - 1, HOLD):
        q = t
        while days[q] in odd or not daily[q]:  # 거래대금이 온전한 가장 가까운 과거의 날
            q -= 1
        f = features(data, daily[q], t)
        val = {c: outcome(by[c], data, t) for c in f}
        out.append({"d": days[t], "end": days[t + 1 + HOLD], "n": len(f), "base": score(val.values()),
                    **{k: score(val[c] for c in v) for k, v in choose(f).items()}})
    return out


def follow(rec, data):
    """기록해 둔 후보의 성적을 최신 확정 종가로 갱신한다. 기간이 끝난 기록은 더 바꾸지 않는다."""
    at, by = {d: i for i, d in enumerate(data["dates"])}, {s[0]: s for s in data["stocks"]}
    for r in rec["live"]:
        if "all" not in r or r["d"] not in at:
            continue
        t = at[r["d"]]
        r["days"] = max(0, min(HOLD, len(data["dates"]) - 2 - t))
        for c in r["all"]:
            if c in by:  # 상장폐지된 종목은 마지막 값을 유지
                r["all"][c] = outcome(by[c], data, t)
        r["base"] = score(r["all"].values())
        for k in METHODS:
            r[k + "_"] = score(r["all"].get(c) for c in r[k])
        if r["days"] == HOLD:
            del r["all"]


def update(data, daily):
    rec = {"test": None, "live": []}
    if os.path.exists(RECORD):
        with open(RECORD, encoding="utf-8") as f:
            rec = json.load(f)
    before = json.dumps(rec)
    # 장중 잠정치로는 뽑지도, 성적을 매기지도 않는다
    if not data["provisional"]:
        if rec["test"] is None:
            rec["test"] = backtest(data, daily)
        day, t = data["dates"][-1], len(data["dates"]) - 1
        if daily[t] and (not rec["live"] or rec["live"][-1]["d"] < day):
            f = features(data, daily[t], t)
            if len(f) < 100:
                raise RuntimeError(f"후보 대상이 너무 적습니다: {len(f)}")
            rec["live"].append({"d": day, "n": len(f), "all": dict.fromkeys(sorted(f)), **choose(f)})
            rec["med"] = {k: round(st.median(x[k] for x in f.values()), 2) for k in ("vol", "win")}
            rec["why"] = {c: {k: round(v, 2) for k, v in f[c].items()} for v in choose(f).values() for c in v}
        follow(rec, data)
    if json.dumps(rec) != before:
        os.makedirs(os.path.dirname(RECORD), exist_ok=True)
        with open(RECORD + ".tmp", "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=0)
        os.replace(RECORD + ".tmp", RECORD)
    if not rec["live"]:
        return
    last = rec["live"][-1]
    pub = {"d": last["d"], "n": last["n"], "med": rec["med"], "why": rec["why"], "picks": {k: last[k] for k in METHODS},
           "hold": HOLD, "test": rec["test"],
           "live": [{"d": r["d"], "days": r.get("days", 0), "base": r.get("base"), **{k: r.get(k + "_") for k in METHODS}}
                    for r in rec["live"]]}
    with open(OUT + ".tmp", "w", encoding="utf-8") as f:
        json.dump(pub, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(OUT + ".tmp", OUT)
