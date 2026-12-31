"""후보 찾기: 코스피200·코스닥150 안에서 지수를 이겨 온 규칙(research/index350.py)을 매일 적용하고 성적을 기록합니다.

- 코스닥150: 위험 신호를 뺀 뒤 1년 최고 종가에 가장 가까운 30종목
- 코스피200: 위험 신호를 뺀 뒤 12개월 상승률(최근 1개월 제외)이 높은 20종목.
  여기에 시가총액 1·2위를 지수 비중만큼(한 종목 최대 10%) 함께 담고, 나머지 돈을 고른 종목에 똑같이 나눈다
- 매달 마지막 거래일의 명단으로 다음 거래일에 교체한다. 이미 담은 종목은 순위가 정원의 1.5배 안이면 유지한다.
- 편입 명단은 공개 자료가 없어 선정 방식대로 재현한 것이다 (6월·12월 중순에 갱신).
- record/record.json: 매일의 명단과 달마다 담은 종목. 한 번 남긴 달의 종목은 바꾸지 않는다. (records 브랜치에 커밋)
- site/picks.json: 화면에 보여줄 요약
조건 숫자를 바꾸면 research/index350.json 의 과거 성적과 맞지 않게 된다.
"""
import bisect
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RECORD = os.path.join(HERE, "record", "record.json")
RESEARCH = os.path.join(HERE, "research")
OUT = os.path.join(HERE, "site", "picks.json")
SEG = {"q150": (1, 150, 30), "k200": (0, 200, 20)}  # 시장, 편입 수, 뽑는 수
CORE = {"q150": 0, "k200": 2}  # 지수 비중만큼 늘 담는 시가총액 상위 종목 수
CAP = .10  # 그 종목들의 한 종목 최대 비중
KEEP, COST = 1.5, .004


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return 0.0


def read(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write(path, data, **kw):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, **kw)
    os.replace(path + ".tmp", path)


def rank(vals):
    """{종목: 값} → {종목: 백분위(0~1, 같은 값은 평균 순위)}"""
    v = sorted(vals.values())
    return {c: (bisect.bisect_left(v, x) + bisect.bisect_right(v, x) + 1) / 2 / len(v) for c, x in vals.items()}


def caution(r):
    tag = (r.get("Dept") or "") + r["Name"]
    return any(w in tag for w in ("관리종목", "투자주의환기", "SPAC", "스팩"))


class Market:
    """data.json과 날짜별 원본 시세를 계산하기 좋은 모양으로 묶은 것"""

    def __init__(self, data, daily, seed):
        self.days, self.daily = data["dates"], daily
        self.odd = set(data["partial"]) | set(data["restored"])
        self.idx = (data["kospi"], data["kosdaq"])
        # 사이트 시세가 2026-03-06부터라서 1년 전 가격은 연구 자료에서 이어 붙인다
        self.pre = len(seed["days"]) if self.days[0] == "2026-03-06" else 0
        self.stock = {}
        for s in data["stocks"]:
            old = seed["close"].get(s[0]) if self.pre and s[14][0] else None
            raw = ([v and v * s[14][0] for v in old] if old else [None] * self.pre) + s[14]
            full, last = [], None
            for v in raw:
                last = v if v is not None else last
                full.append(last)
            self.stock[s[0]] = (s[2], raw, full)

    def amount(self, t):
        """{종목: 최근 20거래일 평균 거래대금}. 하루치가 온전한 날만 쓴다."""
        whole = [i for i in range(t, -1, -1) if self.daily[i] and (i == t or self.days[i] not in self.odd)][:20]
        return {c: sum(num(self.daily[i][c]["Amount"]) for i in whole if c in self.daily[i]) / len(whole) for c in self.daily[t]}

    def base(self, t):
        """t일의 종목별 지표"""
        out, amt, p = {}, self.amount(t), t + self.pre
        for c, r in self.daily[t].items():
            if c not in self.stock or c[-1] != "0":
                continue
            m, raw, full = self.stock[c]
            if not raw[p] or num(r["Volume"]) <= 0 or num(r["Marcap"]) <= 0 or caution(r) or sum(v is not None for v in raw[:p + 1]) < 120:
                continue
            day = [raw[i] / full[i - 1] - 1 for i in range(max(1, p - 59), p + 1) if raw[i] and full[i - 1]]
            if len(day) < 48:
                continue
            year = [v for v in full[max(0, p - 249):p + 1] if v]
            out[c] = {"vol": st.stdev(day), "turn": amt[c] / num(r["Marcap"]), "day": raw[p] / full[p - 1] - 1,
                      "cap": num(r["Marcap"]), "amt": amt[c], "now": num(r["Amount"]), "hi": full[p] / max(year) if len(year) >= 200 else None,
                      "m12": full[p - 20] / full[p - 250] - 1 if p >= 250 and full[p - 250] else None}
        return out

    def risk(self, f):
        """위험 신호: 시가총액 1,000억 원, 평균 거래대금 10억 원 이상인 종목 가운데 변동·거래 과열 상위 10%, 당일 15% 이상 급등"""
        f = {c: v for c, v in f.items() if v["cap"] >= 1e11 and v["amt"] >= 1e9 and v["now"] >= 5e8}
        if len(f) < 100:
            raise RuntimeError(f"대상 종목이 너무 적습니다: {len(f)}")
        vol, turn = (rank({c: v[k] for c, v in f.items()}) for k in ("vol", "turn"))
        why = {c: [k for k, yes in (("vol", vol[c] >= .9), ("turn", turn[c] >= .9), ("day", f[c]["day"] >= .15)) if yes] for c in sorted(f)}
        return {c: w for c, w in why.items() if w}, len(f)

    def choose(self, seg, f, members, hold):
        """그날 명단 [{종목, 근거, 비중(%), 고른 종목인지(p), 초대형 종목인지(b)}]. hold: 지난번에 고른 종목"""
        f = {c: f[c] for c in sorted(members) if c in f}
        if len(f) < len(members) * .8:
            raise RuntimeError(f"{seg} 편입 종목의 시세가 부족합니다: {len(f)}/{len(members)}")
        size, key = SEG[seg][2], {"q150": "hi", "k200": "m12"}[seg]

        def place(k):  # 0~1 순위 (연구 코드와 같은 방식)
            o = sorted(f, key=lambda c: f[c][k])
            return {c: i / (len(o) - 1) for i, c in enumerate(o)}
        vol, turn = place("vol"), place("turn")
        o = sorted((c for c in f if f[c][key] is not None and vol[c] < .9 and turn[c] < .9), key=lambda c: -f[c][key])
        if len(o) < size:
            raise RuntimeError(f"{seg} 후보가 부족합니다: {len(o)}")
        stay = [c for c in o[:int(size * KEEP)] if c in hold][:size]
        got = set(stay + [c for c in o if c not in hold][:size - len(stay)])
        total = sum(v["cap"] for v in f.values())
        big = {c: min(f[c]["cap"] / total, CAP) for c in sorted(f, key=lambda c: -f[c]["cap"])[:CORE[seg]]}
        each = (1 - sum(big.values())) / len(got - set(big))
        return [{"c": c, "v": None if f[c][key] is None else round(f[c][key] * 100, 1), "w": round(100 * big.get(c, each), 3),
                 "p": int(c in got), "b": int(c in big)} for c in [*big, *(c for c in o if c in got and c not in big)]]

    def members(self, seg, t, old):
        """t일 이전 약 6개월의 평균 시가총액으로 재현한 편입 명단"""
        m, size, _ = SEG[seg]
        cap, amt, n = {}, {}, 0
        span = [i for i in range(max(0, t - 122), t + 1) if self.daily[i]]
        for i in span:
            for c, r in self.daily[i].items():
                if c[-1] == "0" and r["MarketId"] == ("KSQ" if m else "STK") and num(r["Close"]) > 0:
                    cap.setdefault(c, []).append(num(r["Marcap"]))
                    amt[c] = amt.get(c, 0) + num(r["Amount"])
        ok = [c for c in sorted(cap) if len(cap[c]) >= len(span) * .9 and c in self.daily[t] and not caution(self.daily[t][c])]
        liquid = set(sorted(ok, key=lambda c: -amt[c])[:int(len(ok) * .85)])
        o = [c for c in sorted(ok, key=lambda c: -sum(cap[c]) / len(cap[c])) if c in liquid]
        top = o[:int(size * .9)]
        stay = [c for c in o[int(size * .9):int(size * 1.1)] if c in old]
        return sorted((top + stay + [c for c in o[int(size * .9):] if c not in stay])[:size])

    def grow(self, c, a, z):
        """a일 종가에 사서 z일 종가까지의 수익률. 상장폐지 등으로 없어졌으면 None"""
        s = self.stock.get(c)
        a, z = a + self.pre, z + self.pre
        return s[2][z] / s[2][a] - 1 if s and s[2][a] else None


def review(rec, mk, t):
    """6월·12월 13일 이후 첫 갱신 때, 4월 말·10월 말까지의 자료로 편입 명단을 다시 만든다."""
    y = int(mk.days[t][:4])
    due = max(d for d in (f"{y - 1}-12-13", f"{y}-06-13", f"{y}-12-13") if d <= mk.days[t])
    if rec["from"] >= due:
        return
    end = due[:5] + ("05-01" if due[5:7] == "06" else "11-01")
    cut = [i for i, d in enumerate(mk.days) if d < end and mk.daily[i]]
    if len(cut) < 100:
        return
    rec["members"] = {k: mk.members(k, cut[-1], set(rec["members"][k])) for k in SEG}
    rec["from"] = mk.days[t]


def month(rec, mk, t):
    """달이 바뀐 첫 거래일에 전달 마지막 거래일의 명단으로 교체하고, 담은 종목의 성적을 갱신한다."""
    for i in range(1, t + 1):
        d, e = mk.days[i - 1], mk.days[i]
        if d[:7] == e[:7] or d < rec["start"] or any(b["d"] == d for b in rec["books"]) or not mk.daily[i - 1]:
            continue
        f, book = mk.base(i - 1), {"d": d, "e": e}
        for k in SEG:
            last = rec["books"][-1] if rec["books"] else None
            held = set(last[k + "_"]["p"]) if last else set()
            # 산 날 거래가 없던 종목은 담지 못한 것으로 본다
            old = {c: w * (1 + last[k][c] / 100) for c, w in last[k + "_"]["w"].items()} if last else {}
            all_ = sum(old.values()) or 1
            got = [x for x in mk.choose(k, f, rec["members"][k], held) if x["c"] in old or num((mk.daily[i] or {}).get(x["c"], {}).get("Volume", 0)) > 0]
            each = sum(x["w"] for x in got)
            w = {x["c"]: round(x["w"] / each * 100, 3) for x in got}
            book[k] = {c: 0 for c in w}
            book[k + "_"] = {"turn": round(sum(abs(w.get(c, 0) / 100 - old.get(c, 0) / all_) for c in {*w, *old}) / 2, 3),
                             "p": [x["c"] for x in got if x["p"]], "w": w}
        rec["books"].append(book)
    at = {d: i for i, d in enumerate(mk.days)}
    for i, bk in enumerate(rec["books"]):
        nxt = rec["books"][i + 1] if i + 1 < len(rec["books"]) else None
        if bk.get("done") or bk["e"] not in at:
            continue
        a, z = at[bk["e"]], at[nxt["e"]] if nxt else t
        for k, (m, _, _) in SEG.items():
            for c in bk[k]:
                g = mk.grow(c, a, z)
                bk[k][c] = bk[k][c] if g is None else round(g * 100, 2)
            s = bk[k + "_"]
            s["r"] = round(sum(v * s["w"][c] / 100 for c, v in bk[k].items()) - s["turn"] * COST * 100, 2)
            s["b"] = round((mk.idx[m][z] / mk.idx[m][a] - 1) * 100, 2)
        bk["to"] = mk.days[z]
        if nxt:
            bk["done"] = 1


def update(data, daily):
    seed = read(os.path.join(RESEARCH, "seed.json"))
    rec = read(RECORD) if os.path.exists(RECORD) else {}
    before = json.dumps(rec)
    if rec.get("v") != 3:  # 예전 방식으로 남긴 기록은 그대로 보관
        rec = {"v": 3, "from": seed["from"], "members": seed["members"], "start": "2026-12-30", "books": [],
               "old": {k: v for k, v in rec.items() if k != "now"}}
    if not data["provisional"]:  # 장중 잠정치로는 뽑지도, 성적을 매기지도 않는다
        mk, t = Market(data, daily, seed["seed"]), len(data["dates"]) - 1
        if daily[t]:
            month(rec, mk, t)
            review(rec, mk, t)
            f = mk.base(t)
            risk, n = mk.risk(f)
            now = {"d": mk.days[t], "n": n, "risk": risk}
            for k in SEG:
                bk = rec["books"][-1] if rec["books"] else None
                x = mk.choose(k, f, rec["members"][k], set(bk[k + "_"]["p"]) if bk else set())
                now[k] = {"list": [{**i, "k": int(bool(bk) and i["c"] in bk[k])} for i in x],
                          "out": sorted(set(bk[k] if bk else ()) - {i["c"] for i in x})}
            rec["now"] = now
    if json.dumps(rec) != before:
        write(RECORD, rec, indent=0)
    if not rec.get("now"):
        return
    pub = {"v": 3, "now": rec["now"], "members": rec["members"], "since": rec["from"], "books": rec["books"],
           "study": read(os.path.join(RESEARCH, "index350.json")), "risk": read(os.path.join(RESEARCH, "history.json"))["methods"]["risk"]}
    write(OUT, pub, separators=(",", ":"))
