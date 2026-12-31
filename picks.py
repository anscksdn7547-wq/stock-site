"""후보 찾기: 14년치 시험(research/backtest.py)으로 확정한 규칙을 매일 적용하고, 그 뒤 성적을 기록합니다.

- 그날 종가까지만 보고 고르고, 다음 거래일 시가에 산 것으로 친다.
- 파는 규칙: 산 값 −10%에 손절, 산 뒤 최고 종가보다 15% 넘게 떨어지면 다음날 시가에 매도, 최대 120거래일.
- record/record.json: 한 번 남긴 날의 후보는 바꾸지 않는다. (배포할 때 records 브랜치에 커밋)
- site/picks.json: 화면에 보여줄 요약
조건 숫자를 바꾸면 research/history.json 의 과거 성적과 맞지 않게 된다.
"""
import bisect
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RECORD = os.path.join(HERE, "record", "record.json")
HISTORY = os.path.join(HERE, "research", "history.json")
OUT = os.path.join(HERE, "site", "picks.json")
METHODS = ("breakout", "calm", "steady")
TOP, COOL, RECENT = 20, 20, 20
COST, STOP, TRAIL, HOLD = .004, .10, .15, 120


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return 0.0


def rank(vals):
    """{종목: 값} → {종목: 백분위(0~1, 같은 값은 평균 순위)}"""
    v = sorted(vals.values())
    return {c: (bisect.bisect_left(v, x) + bisect.bisect_right(v, x) + 1) / 2 / len(v) for c, x in vals.items()}


class Market:
    """data.json과 날짜별 원본 시세를 계산하기 좋은 모양으로 묶은 것"""

    def __init__(self, data, daily):
        self.days, self.daily = data["dates"], daily
        self.odd = set(data["partial"]) | set(data["restored"])
        self.idx = (data["kospi"], data["kosdaq"])
        self.stock = {}
        for s in data["stocks"]:
            full, last = [], None
            for v in s[14]:
                last = v if v is not None else last
                full.append(last)
            self.stock[s[0]] = (s[2], s[14], full)

    def up(self, m, t):
        """지수가 60일 평균보다 위인가"""
        return t >= 59 and self.idx[m][t] > st.fmean(self.idx[m][t - 59:t + 1])

    def signals(self, t):
        """t일의 후보와 위험 신호, 그 근거"""
        snap, f = self.daily[t], {}
        # 거래대금은 하루치가 온전한 최근 20거래일의 평균
        whole = [i for i in range(t, -1, -1) if self.daily[i] and (i == t or self.days[i] not in self.odd)][:20]
        for c, (m, raw, full) in self.stock.items():
            r = snap.get(c)
            if c[-1] != "0" or not r or not raw[t] or num(r["Volume"]) <= 0 or num(r["Marcap"]) < 1e11 or num(r["Amount"]) < 5e8:
                continue
            tag = (r.get("Dept") or "") + r["Name"]
            if any(w in tag for w in ("관리종목", "투자주의환기", "SPAC", "스팩")) or sum(v is not None for v in raw[:t + 1]) < 120:
                continue
            amt = sum(num(self.daily[i][c]["Amount"]) for i in whole if c in self.daily[i]) / len(whole)
            if amt < 1e9:
                continue
            b = self.idx[m]
            day = [raw[i] / full[i - 1] - 1 for i in range(t - 59, t + 1) if raw[i] and full[i - 1]]
            x = [raw[i] / full[i - 1] - b[i] / b[i - 1] for i in range(t - 59, t + 1) if raw[i] and full[i - 1]]
            seen = [v for v in full[max(0, t - 199):t + 1] if v]
            if len(day) < 48 or not full[t - 60]:
                continue
            f[c] = {"vol": st.stdev(day), "tev": st.stdev(x), "win": sum(v > 0 for v in x) / len(x), "turn": amt / num(r["Marcap"]),
                    "ex60": full[t] / full[t - 60] - b[t] / b[t - 60], "day": raw[t] / full[t - 1] - 1, "volx": num(r["Amount"]) / amt,
                    "hi": full[t] / max(seen), "hn": len(seen), "n": len(x)}
        if len(f) < 100:
            raise RuntimeError(f"후보 대상이 너무 적습니다: {len(f)}")
        q = {k: rank({c: v[k] for c, v in f.items()}) for k in ("vol", "tev", "win", "turn", "ex60")}
        order = sorted(f)
        up = [self.up(0, t), self.up(1, t)]
        out = {
            "breakout": sorted((c for c in order if f[c]["hn"] >= 160 and f[c]["hi"] >= .9999 and f[c]["volx"] > 1.5 and f[c]["day"] < .15
                                and q["vol"][c] < .35 and q["turn"][c] < .35 and up[self.stock[c][0]]), key=lambda c: q["vol"][c]),
            "calm": sorted(order, key=lambda c: q["tev"][c])[:TOP],
            "steady": sorted(order, key=lambda c: -q["win"][c] - q["ex60"][c] * 1e-3)[:TOP],
        }
        risk = {}
        for c in order:
            w = [k for k, yes in (("vol", q["vol"][c] >= .9), ("turn", q["turn"][c] >= .9), ("day", f[c]["day"] >= .15)) if yes]
            if w:
                risk[c] = w
        why = {c: {"tev": round(f[c]["tev"] * 100, 1), "win": round(f[c]["win"] * f[c]["n"]), "n": f[c]["n"], "volx": round(f[c]["volx"], 1),
                   "vol": max(1, round(q["vol"][c] * 100))} for k in METHODS for c in out[k]}
        med = {"tev": round(st.median(v["tev"] for v in f.values()) * 100, 1), "win": round(st.median(v["win"] for v in f.values()) * 60)}
        return {"n": len(f), "up": up, "risk": risk, "why": why, "med": med, **out}

    def follow(self, c, t):
        """t일 신호대로 다음 거래일 시가에 샀을 때의 현재 상태"""
        if c not in self.stock:
            return None  # 상장폐지: 마지막으로 남긴 상태를 유지
        m, raw, full = self.stock[c]
        T, b = len(self.days), self.idx[m]
        if t + 1 >= T:
            return {"s": "wait"}

        def px(i, k):  # 액면분할 등을 반영한 시가·고가·저가. 원본에 없으면 종가
            r = self.daily[i] and self.daily[i].get(c)
            v = num(r.get(k)) if r else 0
            return v * raw[i] / num(r["Close"]) if v and num(r["Close"]) else raw[i]
        first = (self.daily[t + 1] or {}).get(c, {})
        if not raw[t + 1] or num(first.get("Open")) <= 0 or num(first.get("High")) and num(first["High"]) <= num(first["Low"]):
            return {"s": "skip"}  # 거래정지이거나 하루 종일 상한가여서 살 수 없었던 경우
        e = px(t + 1, "Open")
        peak, sell = e, None

        def done(i, price, why):
            r = price / e - 1 - COST
            return {"s": why, "e": round(e, 2), "at": self.days[i], "days": i - t, "r": round(r * 100, 2), "x": round((r - b[i] / b[t] + 1) * 100, 2)}
        for i in range(t + 1, min(T, t + HOLD + 1)):
            if not raw[i]:
                continue
            if sell:
                return done(i, px(i, "Open"), "trail")
            if px(i, "Low") <= e * (1 - STOP) * (1 + 1e-9):
                return done(i, e * (1 - STOP) if i == t + 1 else min(px(i, "Open"), e * (1 - STOP)), "stop")
            peak = max(peak, raw[i])
            sell = raw[i] < peak * (1 - TRAIL)
        if t + HOLD < T:
            return done(t + HOLD, full[t + HOLD], "time")
        return {**done(T - 1, full[T - 1], "sell" if sell else "open"), "line": round(max(e * (1 - STOP), peak * (1 - TRAIL)), 2)}


CLOSED = ("stop", "trail", "time", "skip")


def summary(trades):
    d = [x for x in trades if x["s"] in ("stop", "trail", "time")]
    if not d:
        return {"n": 0, "open": sum(x["s"] in ("open", "sell") for x in trades)}
    w, l = [x["r"] for x in d if x["r"] > 0], [x["r"] for x in d if x["r"] <= 0]
    return {"n": len(d), "open": sum(x["s"] in ("open", "sell") for x in trades), "win": round(100 * len(w) / len(d)),
            "pay": round(st.fmean(w) / -st.fmean(l), 2) if w and l and st.fmean(l) else None,
            "avg": round(st.fmean(x["r"] for x in d), 2), "ex": round(st.fmean(x["x"] for x in d), 2)}


def renew(x, state):
    if state:
        x.pop("line", None)  # 판 뒤에는 매도 기준이 없다
        x.update(state)


def update(data, daily):
    rec = {}
    if os.path.exists(RECORD):
        with open(RECORD, encoding="utf-8") as f:
            rec = json.load(f)
    before = json.dumps(rec)
    if rec.get("v") != 2:  # 예전 네 가지 방식으로 남긴 기록은 그대로 보관
        rec = {"v": 2, "days": [], "trades": [], "old": rec.get("live", [])}
    if not data["provisional"]:  # 장중 잠정치로는 뽑지도, 성적을 매기지도 않는다
        mk = Market(data, daily)
        at, t = {d: i for i, d in enumerate(mk.days)}, len(mk.days) - 1
        if daily[t] and (not rec["days"] or rec["days"][-1] < mk.days[t]):
            s = mk.signals(t)
            for k in METHODS:
                # 같은 종목은 20거래일 안에 다시 세지 않는다
                held = {x["c"] for x in rec["trades"] if x["m"] == k and x["d"] in at and t - at[x["d"]] < COOL}
                rec["trades"] += [{"m": k, "c": c, "d": mk.days[t], "s": "wait"} for c in s[k] if c not in held]
            rec["days"].append(mk.days[t])
            # 최근 신호 목록: 기록을 시작하기 전 날짜도 같은 규칙으로 계산해 보여준다
            recent, last = [], {}
            for i in range(max(160, t - RECENT + 1), t + 1):
                if daily[i] and mk.days[i] not in mk.odd:
                    for c in (s if i == t else mk.signals(i))["breakout"]:
                        if i - last.get(c, -99) >= COOL:
                            recent.append({"c": c, "d": mk.days[i]})
                            last[c] = i
            rec["now"] = {"d": mk.days[t], **s, "recent": recent}
        for x in rec["trades"]:
            if x["s"] not in CLOSED and x["d"] in at:
                renew(x, mk.follow(x["c"], at[x["d"]]))
        for x in rec["now"]["recent"]:
            if x["d"] in at:
                renew(x, mk.follow(x["c"], at[x["d"]]))
    if json.dumps(rec) != before:
        os.makedirs(os.path.dirname(RECORD), exist_ok=True)
        with open(RECORD + ".tmp", "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=0)
        os.replace(RECORD + ".tmp", RECORD)
    if not rec.get("now"):
        return
    with open(HISTORY, encoding="utf-8") as f:
        history = json.load(f)
    pub = {"v": 2, "now": rec["now"], "history": history, "since": rec["days"][0],
           "live": {k: summary([x for x in rec["trades"] if x["m"] == k]) for k in METHODS},
           "trades": [x for x in rec["trades"] if x["s"] not in ("wait", "skip")][-300:]}
    with open(OUT + ".tmp", "w", encoding="utf-8") as f:
        json.dump(pub, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(OUT + ".tmp", OUT)
