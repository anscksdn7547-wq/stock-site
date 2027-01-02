"""저점돌파 찾기: 주가가 높았던 종목이 크게 떨어져 낮은 자리에서 오래 횡보하다가, 아직 바닥에 가까울 때 60일 평균선을 위로 뚫으면 찾아 점수를 매긴다

- 찾는 모습: 종가가 3년 최고 종가보다 30% 넘게 아래이고, 25% 폭의 띠 안에서 120거래일 넘게 횡보하던 종목(띠 아래로 벗어난 날은 열에 하나까지 봐준다)이
  60일 평균선 아래에 머물다가(넘기 전 20거래일 가운데 위에 있던 날이 10일까지) 위로 넘어선 것. 횡보 구간에서 가장 낮은 종가(바닥)보다 30% 안쪽이어야 한다
  넘어선 지 20거래일 안이고, 그동안 계속 평균선 위이고, 넘어선 날보다 10% 넘게 오르지 않았고, 지금도 바닥에서 30% 안쪽이면 목록에 남는다
  (같은 자리에서 평균선 아래 3% 안까지 온 종목은 '신호를 기다리는 종목'으로 따로 보여준다)
- 점수(0~100): 세력찾기 점수(flow.py)가 2007~2020년에 이 모습이던 종목 가운데 아래에서 몇 %인지. 50점이 안 되는 종목은 과거에 비슷한 종목보다 못했으므로 목록에서 뺀다
- 목록에 새로 오른 종목은 다음 거래일 시가에 샀다고 보고 20·60·120·250거래일 뒤의 수익률과, 횡보 구간의 가장 높은 종가를 넘은 날, 원래 주가(3년 최고 종가)에 닿은 날
  또는 바닥보다 3% 아래로 무너진 날을 남긴다. 한 번 남긴 값은 고치지 않는다
- record/low.json: 지금 목록과 지난 종목의 수익률, record/high.json: 이어서 쓸 3년 최고 종가와 그래프 (records 브랜치)
- site/low.json: 화면에 보여줄 요약
공식의 숫자와 과거 성적은 research/low.json 에 있다. 만들고 검증한 과정은 research/low_study.py
"""
import bisect
import os
import sys
from itertools import accumulate

import flow
from picks import HERE, RESEARCH, num, read, write

RECORD, HIGH, OUT = (os.path.join(HERE, *p) for p in (("record", "low.json"), ("record", "high.json"), ("site", "low.json")))
VER = 4  # 기록의 방식 번호. 2까지는 평균선의 정배열과 5일선이 20일선을 넘는 것을, 3은 횡보 구간의 가장 높은 종가를 넘는 것을 보았다
START, SINCE = "2026-12-30", "2026-12-29"  # 목록을 만들기 시작한 날과, 연구 자료가 끝나 여기서 이어 계산하는 첫날
FALL, BAND, SLIP, LONG, MOST, YEARS3 = .30, .25, .10, 120, 250, 750  # 뜻은 research/low_study.py
LINE, BACK, UNDER, DEEP, RUN, FRESH, NEAR, FLOOR, CUT = 60, 20, 10, .30, .10, 20, .03, .03, 50
UP, DOWN = 1 + 1e-6, 1 - 1e-6  # 기준가로 이어 붙인 가격의 소수점 오차를 넘어설 때만 높다, 낮다고 본다
AFTER = (20, 60, 120, 250)  # 수익률을 남기는 거래일
RENEW, RECENT = 120, 100  # 3년 최고 종가를 다시 잡는 간격, 사이트 시세로 늘 알 수 있어 적지 않는 최근 거래일
PACK, SHOW = 5, {"top": 40, "wait": 15}  # 3년 그래프에서 사이트 시세보다 앞선 날을 묶는 단위(묶음의 날짜는 첫날), 그래프를 만드는 종목 수


def peaks(tape, c, n, base):
    """n번째 거래일에서 거꾸로 볼 때 차례로 더 높아지는 종가 [며칠 전, 그날 종가의 몇 배, …]. 마지막이 3년 최고 종가다.
    사이트 시세로는 1년 남짓만 알 수 있어 그 앞은 base(어느 날까지의 같은 목록)로 잇는다"""
    s, out, top = tape.stock(c)[0], [], 0
    C, m = s["C"], bisect.bisect_right(s["D"], base["t"], 0, n)  # m: base의 날까지 거래한 날수
    old = base["rows"].get(c, []) if m else []
    far = [(k + n - m, r * C[m - 1]) for k, r in zip(old[::2], old[1::2])]
    for k, q in (*((k, C[n - 1 - k]) for k in range(min(n, YEARS3))), *far):
        if k < YEARS3 and q > top * UP:
            top = q
            out += [k, q / C[n - 1]]
    return out


def zone(C, e):
    """e번째 날에서 거꾸로 센 횡보 구간 (날수, 그동안의 가장 높은 종가, 가장 낮은 종가). 가장 높은 종가에서 25% 아래까지를 띠로 보고, 띠 아래로 벗어난 날이 10%까지인 가장 긴 기간을 고른다"""
    top = line = cut = 0.
    out = best = 0
    for k in range(min(MOST, e + 1)):
        v = C[e - k]
        if v > top:
            top, cut = v, v * (1 - BAND) * DOWN
            out = sum(x < cut for x in C[e - k:e + 1])
        else:
            out += v < cut
        if out > SLIP * MOST:
            break
        if out <= SLIP * (k + 1):
            best, line = k + 1, top
    return best, line, min(C[e - best + 1:e + 1], default=0.)


def stage(C, far, high):
    """종가들(거래가 있던 날만)과 3년 최고 종가(며칠 전, 지금의 몇 배)로 본 모습
    step 조건을 몇 개 채웠나(1 크게 떨어짐, 2 오래 횡보, 3 낮은 자리에서 60일선을 넘음), wait 신호를 기다리는지, ago 신호가 난 지 며칠, gain 신호가 난 날의 몇 배인지,
    days 횡보한 날수, line·top·low 60일선과 횡보 구간의 가장 높은·낮은 종가가 지금의 몇 배인지"""
    i, now = len(C) - 1, C[-1]
    old = now * high * (1 - FALL) * UP  # 이 값 아래면 크게 떨어진 것이다
    if now > old:
        return {"step": 0, "wait": False}
    mean = lambda j: sum(C[j - LINE + 1:j + 1]) / LINE
    above = {j: j >= LINE - 1 and C[j] > mean(j) * UP for j in range(max(0, i - FRESH - BACK - 1), i + 1)}
    j = i
    while j > 0 and above[j - 1] and i - j <= FRESH:
        j -= 1
    if above[i] and i - j <= FRESH and j >= LINE + BACK and sum(above[k] for k in range(j - BACK, j)) <= UNDER and far > i - j and C[j] <= old and now <= C[j] * (1 + RUN) * UP:
        days, top, low = zone(C, j - 1)
        if days >= LONG and C[j] <= top * UP and max(now, C[j]) <= low * (1 + DEEP) * UP:
            return {"step": 3, "wait": False, "ago": i - j, "gain": now / C[j], "days": days, "line": mean(i) / now, "top": top / now, "low": low / now}
    days, top, low = zone(C, i)
    if days < LONG:
        return {"step": 1, "wait": False}
    wait = i >= LINE + BACK and not above[i] and now >= mean(i) * (1 - NEAR) * DOWN and sum(above[k] for k in range(i - BACK + 1, i + 1)) <= UNDER and now <= low * (1 + DEEP) * UP
    return {"step": 2, "wait": wait, "days": days, "line": mean(i) / now if i >= LINE - 1 else 0., "top": top / now, "low": low / now}


def grade(v, rule):
    """점수를 0~100으로: 과거 후보 가운데 아래에서 몇 %인지"""
    g = rule["grades"]
    k = bisect.bisect_right(g, v)
    if k in (0, len(g)):
        return 100. * (k > 0)
    return round(100 * (k - 1 + (v - g[k - 1]) / (g[k] - g[k - 1])) / (len(g) - 1), 1)


def won(p):
    return round(p) if p >= 1000 else round(p, 1)


def closes(tape, c, t, base):
    """t일까지의 종가와, 그 앞에 연구 자료에서 이어 붙인 날수"""
    s = tape.stock(c)[0]
    old = [x * s["C"][0] for x in base["old"].get(c, [])]
    return old + s["C"][:bisect.bisect_right(s["D"], t)], len(old)


def thin(D, C, cuts):
    """날 번호 D의 종가 C를 cuts로 나눈 토막마다 한 값으로 줄인다. 그 뒤로 다시 넘지 못한 종가가 토막에 있으면 그것을, 없으면 토막의 마지막 종가를 남긴다"""
    out, j = [], bisect.bisect_left(D, cuts[-1])
    top = max(C[j:], default=0)
    for a in cuts[-2::-1]:
        i = bisect.bisect_left(D, a, 0, j)
        v = max(C[i:j], default=0)
        out.append(None if i == j else v if v >= top else C[j - 1])
        top, j = max(top, v), i
    return out[::-1]


def early(tape, t, base):
    """3년 그래프에서 사이트 시세보다 앞선 부분: base에 줄여 둔 값 가운데 쓸 자리"""
    n = sum(d < tape.days[0] for d in base["when"])
    return slice(max(0, n - max(0, YEARS3 - t - 1 + PACK - 1) // PACK), n)


def path(tape, t, c, base, up):
    """최근 3년의 종가. 지금 주가에 맞춘 원 단위, 거래가 없던 날은 null. up: 3년 최고 종가가 지금의 몇 배인지"""
    s, part = tape.stock(c)[0], early(tape, t, base)
    n, m = (bisect.bisect_right(s["D"], x) for x in (t, base["t"]))
    old, at = base["path"].get(c) if m else None, dict(zip(s["D"][:n], s["C"]))
    unit, top = num(tape.daily[tape.site[t]][c]["Close"]) / s["C"][n - 1], up * s["C"][n - 1]
    far = [x and x * s["C"][m - 1] for x in old[part]] if old else [None] * (part.stop - part.start)
    # 3년 최고 종가보다 높은 값은 3년보다 앞선 날의 것이라 뺀다. 거래정지가 있던 종목은 최고 종가가 그래프의 첫날보다 며칠 앞설 수 있다
    return [won(unit * min(x, top)) if x and x < top * 1.001 else None for x in (*far, *(at.get(k) for k in range(max(0, t + 1 - YEARS3), t + 1)))]


def look(tape, near, d, model, rule, base, was):
    """d일 종가로 만든 목록. near: 세력찾기와 함께 쓰는 시세, was: 하루 전 순위"""
    f, _, total, parts = flow.marks(near, near.at[d], model)
    t, pct, high, shape, seen = tape.at[d], lambda x: round(100 * x, 1), {}, {}, []
    for i, c in enumerate(f):
        C, more = closes(tape, c, t, base)
        high[c] = peaks(tape, c, len(C) - more, base)[-2:]
        x = shape[c] = stage(C, *high[c])
        if (x["step"] == 3 or x["wait"]) and grade(total[i], rule) >= CUT:
            seen.append((x["step"], total[i], c, parts[i]))
    seen.sort(key=lambda x: (-x[0], -x[1], x[2]))
    year = [x for k in tape.days[max(0, t - 249):t + 1] if (x := tape.index["kospi"].get(k, (0, 0))[1])]
    out = {"seen": len(f), "steps": [*(sum(x["step"] >= k for x in shape.values()) for k in (1, 2, 3)), sum(x[0] == 3 for x in seen)], "kospi": pct(year[-1] / max(year) - 1),  # 코스피가 1년 고점에서 내려온 정도
           "rank": {}, "top": {}, "wait": {}, "goal": {}}
    for step, v, c, part in seen:
        (C, more), (far, up), x = closes(tape, c, t, base), high[c], shape[c]
        D, price, n, ago = tape.stock(c)[0]["D"], num(tape.daily[tape.site[t]][c]["Close"]), len(C), x.get("ago")
        k = n - x["days"] - (0 if ago is None else ago + 1) - more  # 횡보를 시작한 날
        # [점수, 점수를 나눈 값, 원래 주가(3년 최고 종가)보다 얼마나 아래인지, 원래 주가, 그것이 며칠 전인지, 횡보한 날수, 그 첫날, 60일선, 횡보 구간의 가장 높은 종가, 바닥(가장 낮은 종가), 무너지는 선, 바닥보다 얼마나 위인지, 가장 높은 종가까지 남은 정도, 5일선이 20일선 위인지]
        mine = [grade(v, rule), [round(p, 2) for p in part], pct(1 / up - 1), won(price * up), far, x["days"], tape.days[D[k]] if k >= 0 else None, *(won(price * y) for y in (x["line"], x["top"], x["low"], x["low"] * (1 - FLOOR))),
                pct(1 / x["low"] - 1), pct(x["top"] - 1), int(sum(C[-5:]) / 5 > sum(C[-20:]) / 20 * UP)]
        if step == 3:
            out["rank"][c] = len(out["rank"]) + 1
            out["top"][c] = [out["rank"][c], was.get(c), *mine, ago, tape.days[D[n - more - 1 - ago]], pct(x["gain"] - 1)]
            out["goal"][c] = [float(f"{y:.7g}") for y in (up, x["top"], x["low"] * (1 - FLOOR))]
        else:
            out["wait"][c] = mine
    out["line"] = {c: path(tape, t, c, base, high[c][1]) for k, n in SHOW.items() for c in list(out[k])[:n]}
    out["days"] = [*base["when"][early(tape, t, base)], *tape.days[max(0, t + 1 - YEARS3):t + 1]]
    return out


def follow(tape, t, e, cost):
    """목록에 새로 오른 다음 거래일 시가에 샀을 때의 수익률(비용을 뺀 %)과 같은 동안의 코스피, 원래 주가에 닿았거나(1) 바닥 아래로 무너진(2) 날(end), 그 전에 횡보 구간의 가장 높은 종가를 넘은 날(over). 상한가로 시작해 살 수 없었으면 None"""
    a = tape.at.get(e["d"])
    if a is None or e["r"][-1] is not None:
        return e
    first = next((x for x in range(a + 1, t + 1) if tape.whole[x]), None)
    if first is None:
        return e
    (s, path), g, h, last = tape.stock(e["c"]), 1, 1, min(t, a + AFTER[-1])
    if not flow.can(path, first, True):
        return None
    for x in range(first, last + 1):
        o, day, *_ = path.get(x, (1, 1))
        g *= day / o if x == first else day
        h *= tape.bench("kospi", x, "rest" if x == first else "day")
        now = [round(100 * (g * (1 - cost / 2) ** 2 - 1), 1), round(100 * (h - 1), 1)]
        if x - a in AFTER and e["r"][AFTER.index(x - a)] is None:
            e["r"][AFTER.index(x - a)], e["k"][AFTER.index(x - a)] = now
    e["now"] = now
    n = bisect.bisect_right(s["D"], a)
    for j in range(n, bisect.bisect_right(s["D"], last) if n and not e.get("end") else n):
        kind = 1 if s["H"][j] >= s["C"][n - 1] * e["up"] * DOWN else 2 if s["C"][j] < s["C"][n - 1] * e["dn"] * DOWN else 0
        if kind == 1 or not kind and s["C"][j] > s["C"][n - 1] * e["top"] * UP:
            e["over"] = e.get("over") or tape.days[s["D"][j]]
        if kind:
            e["end"] = [kind, tape.days[s["D"][j]]]
            break
    return e


def advance(rec, data, daily, index, study, long):
    """아직 반영하지 않은 거래일을 차례로 계산한 기록과, 다시 잡은 3년 최고 종가(그럴 때가 아니면 None)를 돌려준다"""
    fresh = lambda c, n, d, s, up, top, dn: {"c": c, "n": n, "d": d, "s": s, "up": up, "top": top, "dn": dn, "r": [None] * 4, "k": [None] * 4}
    if rec.get("v") != VER:
        rec = {"v": VER, "last": None, "now": {}, "listed": study["listed"], "past": [fresh(*x) for x in study["past"]]}
    todo, high = [d for d in data["dates"] if d > (rec["last"] or "") and d >= SINCE], None
    if todo:
        near, rule = flow.shared(data, daily, index), study["rule"]
        tape = flow.Tape(*long, read(os.path.join(RESEARCH, "flow_seed.json.gz")), index) if long else near
        if not tape.whole[tape.at[todo[-1]]]:
            raise RuntimeError(f"{todo[-1]} 시세가 덜 들어왔습니다")
        model, base = read(os.path.join(RESEARCH, "flow_model.json")), highs(tape, todo[0])
        for d in todo:
            t = tape.at[d]
            if tape.whole[t]:
                now = look(tape, near, d, model, rule, base, rec["now"].get("rank", {}))
                for c in now["top"]:
                    if t - tape.at.get(rec["listed"].get(c), -99) > FRESH:  # 앞선 20거래일 동안 목록에 없던 종목만 새로 센다
                        rec["past"].append(fresh(c, tape.daily[tape.site[t]][c]["Name"], d, now["top"][c][2], *now["goal"][c]))
                    rec["listed"][c] = d
                rec["listed"] = {c: x for c, x in rec["listed"].items() if t - tape.at.get(x, -99) <= FRESH}
                rec["now"] = {"d": d, **now}
            rec["last"] = d
        rec["past"] = [e for e in (follow(tape, t, e, rule["cost"]) for e in rec["past"]) if e]
        if t - base["t"] > RENEW:
            high = renew(tape, t, base)
    return rec, high


def renew(tape, t, base):
    """기준일이 사이트 시세의 창(약 1년 반) 밖으로 나가기 전에, t일을 기준으로 다시 잡은 3년 최고 종가와 그래프 (record/high.json)"""
    rows, path, part, cuts = {}, {}, early(tape, t, base), list(range(0, max(0, t - 250) + 1, PACK))  # cuts: 다음에 다시 잡기 전에 창에서 빠져나갈 날들
    short = lambda x, n: float(f"{x:.{n}g}")
    for c in tape.daily[tape.site[t]]:
        s = tape.stock(c)[0] if c[-1] == "0" else {"D": []}
        D, n, m = s["D"], *(bisect.bisect_right(s["D"], x) for x in (t, base["t"]))
        if n:
            p, near, last = peaks(tape, c, n, base), n - bisect.bisect_right(D, t - RECENT), s["C"][n - 1]
            rows[c] = [x for k, r in zip(p[::2], p[1::2]) if k >= near for x in (k, short(r, 7))]
            old = base["path"].get(c) if m else None
            far = [x and x * s["C"][m - 1] for x in old[part]] if old else [None] * (part.stop - part.start)
            path[c] = [x and short(x / last, 4) for x in (*far, *thin(D[:n], s["C"][:n], cuts))]
    return {"d": tape.days[t], "rows": rows, "when": [*base["when"][part], *(tape.days[k] for k in cuts[:-1])], "path": path}


def highs(tape, first=None):
    """3년 최고 종가를 이어 셀 목록(rows)과 그래프의 앞부분(when, path: 기준일 종가의 몇 배). 기록에 새로 잡아 둔 것이 있으면 그것을, 없으면 연구 자료를 쓴다.
    first: 계산할 첫날. 그보다 뒤에 잡아 둔 것은 쓰지 않는다(기록을 처음부터 다시 만들 때). old: 시세의 첫날보다 앞선 종가(첫 종가의 몇 배)"""
    seed = read(os.path.join(RESEARCH, "low_seed.json.gz"))
    base = read(HIGH) if os.path.exists(HIGH) else seed
    if first and base["d"] > first:
        base = seed
    return {"t": tape.at[base["d"]], "old": seed["old"] if tape.days[0] == seed["from"] else {}, **{k: base[k] for k in ("rows", "when", "path")}}


def update(data, daily, index, long=None):
    """index: {"kospi"|"kosdaq": {날짜: (시가, 종가)}}, long: 횡보 구간을 1년 넘게 거슬러 볼 더 긴 시세 (data, daily). 없으면 data와 daily로 충분한 것이다.
    어느 날 종가로 계산됐는지 돌려준다"""
    load = lambda: read(RECORD) if os.path.exists(RECORD) else {}
    rec, study, high = load(), read(os.path.join(RESEARCH, "low.json")), None
    if not data["provisional"]:  # 장중 잠정치로는 계산하지 않는다
        try:
            rec, high = advance(rec, data, daily, index, study, long)
        except Exception as e:  # 하루치를 못 해도 앞서 계산한 내용은 계속 보여주고, 다음 갱신 때 다시 한다
            print(f"::warning::저점돌파 찾기 계산을 다음 갱신으로 미룹니다: {type(e).__name__} {e}", file=sys.stderr)
            rec = load()
        finally:
            flow.made.clear()
    if rec.get("v") != VER or not rec["now"]:
        return None
    if rec != load():
        write(RECORD, rec, separators=(",", ":"))
    if high:  # 기록을 먼저 남긴다. 그 사이에 멈추면 다음 갱신 때 다시 잡는다
        write(HIGH, high, separators=(",", ":"))
    write(OUT, {"v": VER, "now": {k: v for k, v in rec["now"].items() if k not in ("rank", "goal")}, "live": START, "past": [[e["c"], e["n"], e["d"], e["s"], e["r"], e["k"], e.get("now"), e.get("end"), e.get("over")] for e in rec["past"][-800:]], "themes": study["rule"]["themes"],
                "rule": {"cost": study["rule"]["cost"], "long": LONG, "most": MOST, "fresh": FRESH, "cut": CUT}, "study": {k: v for k, v in study.items() if k not in ("rule", "past", "listed")}}, separators=(",", ":"))
    return rec["now"]["d"]
