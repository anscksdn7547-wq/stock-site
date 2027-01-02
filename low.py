"""저점돌파 찾기: 크게 떨어져 횡보하던 종목 가운데 평균선이 정배열이고 5일선이 20일선을 막 넘은 종목을 날마다 찾아 점수를 매긴다

- 찾는 모습: 3년 최고 종가보다 30% 넘게 아래, 60거래일 종가의 폭 40% 안, 20일선 > 120일선 > 240일선, 5일선이 20일선을 넘은 지 20거래일 안
  (5일선이 아직 20일선 아래인 종목은 '기다리는 종목'으로 따로 보여준다)
- 점수(0~100): 다섯 가지 특징의 그날 순위와 세력찾기 점수(flow.py)를 반씩 섞는다. 2007~2020년에 이 모습이던 종목 가운데 아래에서 몇 %인지를 나타낸다
- 목록에 새로 오른 종목은 다음 거래일 시가에 샀다고 보고 20·60·120·250거래일 뒤의 수익률을 남긴다. 한 번 남긴 값은 고치지 않는다
- record/low.json: 지금 목록과 지난 종목의 수익률, record/high.json: 이어서 쓸 3년 최고 종가 (records 브랜치)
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
VER = 1  # 기록의 방식 번호
START = "2026-12-30"  # 이날 종가로 처음 목록을 만든다. 그 전의 종목은 연구에서 계산한 것이다
FALL, WIDTH, FRESH, YEARS3 = .30, .40, 20, 750
AFTER = (20, 60, 120, 250)  # 수익률을 남기는 거래일
RENEW, RECENT = 120, 100  # 3년 최고 종가를 다시 잡는 간격, 사이트 시세로 늘 알 수 있어 적지 않는 최근 거래일


def peaks(tape, c, n, base):
    """n번째 거래일에서 거꾸로 볼 때 차례로 더 높아지는 종가 [며칠 전, 그날 종가의 몇 배, …]. 마지막이 3년 최고 종가다.
    사이트 시세로는 1년 남짓만 알 수 있어 그 앞은 base(어느 날까지의 같은 목록)로 잇는다"""
    s, out, top = tape.stock(c)[0], [], 0
    C, m = s["C"], bisect.bisect_right(s["D"], base["t"], 0, n)  # m: base의 날까지 거래한 날수
    old = base["rows"].get(c, []) if m else []
    far = [(k + n - m, r * C[m - 1]) for k, r in zip(old[::2], old[1::2])]
    for k, q in (*((k, C[n - 1 - k]) for k in range(min(n, YEARS3))), *far):
        if k < YEARS3 and q > top:
            top = q
            out += [k, q / C[n - 1]]
    return out


def stage(C, high):
    """종가들(거래가 있던 날만)과 3년 최고 종가(지금의 몇 배)로 본 모습
    [조건을 몇 개 채웠나, 60일 폭, 5일선이 20일선을 넘은 지 며칠(아래면 None), 120일선만 아직 240일선 아래일 때 그 차이]
    조건: 1 크게 떨어짐, 2 횡보, 3 정배열, 4 5일선이 20일선 위이고 넘은 지 20거래일 안"""
    n, wide = len(C), max(C[-60:]) / min(C[-60:]) - 1
    if 1 / high - 1 > -FALL or wide > WIDTH or n < 240:
        return [int(1 / high - 1 <= -FALL and 1 + (wide <= WIDTH)), wide, None, None]
    sums = [0., *accumulate(C)]
    ma = lambda k, i=n: (sums[i] - sums[i - k]) / k
    a, b, c = ma(20), ma(120), ma(240)
    if not a > b > c:
        return [2, wide, None, b / c - 1 if a > c >= b else None]
    ago = 0
    while ago < n - 21 and ma(5, n - ago) > ma(20, n - ago):
        ago += 1
    return [3 + (0 < ago <= FRESH + 1), wide, ago - 1 if ago else None, None]


def points(q, total, rule):
    """순위(0~250)와 세력찾기 점수 → 점수와, 점수를 여섯 가지로 나눈 값(보통 후보와의 차이)"""
    mid, sd, m, z = rule["scale"]
    part = [sum(w * (q[k] / 125 - 1) for k, w in v.items()) / len(v) for v in rule["themes"].values()]
    return (sum(part) - sum(mid)) / sd + (total - m) / z, [*((p - a) / sd for p, a in zip(part, mid)), (total - m) / z]


def grade(v, rule):
    """점수를 0~100으로: 과거 후보 가운데 아래에서 몇 %인지"""
    g = rule["grades"]
    k = bisect.bisect_right(g, v)
    if k in (0, len(g)):
        return 100. * (k > 0)
    return round(100 * (k - 1 + (v - g[k - 1]) / (g[k] - g[k - 1])) / (len(g) - 1), 1)


def won(p):
    return round(p) if p >= 1000 else round(p, 1)


def lines(tape, t, c):
    """최근 60거래일의 [종가, 5일선, 20일선, 120일선, 240일선]. 지금 주가에 맞춘 원 단위, 셀 수 없는 날은 null"""
    s = tape.stock(c)[0]
    sums = [0., *accumulate(s["C"])]
    unit = num(tape.daily[tape.site[t]][c]["Close"]) / s["C"][bisect.bisect_right(s["D"], t) - 1]
    out = []
    for x in range(t - 59, t + 1):
        n = bisect.bisect_right(s["D"], x)
        row = [unit * (sums[n] - sums[n - k]) / k if n >= k else None for k in (1, 5, 20, 120, 240)]
        out.append([p and won(p) for p in row])
    return out


def look(tape, t, model, rule, base, was):
    """t일 종가로 만든 목록. was: 하루 전 순위"""
    f, q, total, _ = flow.marks(tape, t, model)
    codes, high, shape = list(f), {}, {}
    for c in codes:
        s = tape.stock(c)[0]
        n = bisect.bisect_right(s["D"], t)
        high[c] = peaks(tape, c, n, base)[-1]
        shape[c] = stage(s["C"][:n], high[c])
    q = q | {"h750": flow.place([1 / high[c] - 1 for c in codes])}
    seen = []
    for i, c in enumerate(codes):
        if shape[c][0] >= 3 and (shape[c][0] == 4 or shape[c][2] is None):  # 넘은 지 20거래일이 지난 종목은 뺀다
            v, part = points({k: x[i] for k, x in q.items()}, total[i], rule)
            seen.append((shape[c][0], v, c, part))
    seen.sort(key=lambda x: (-x[0], -x[1], x[2]))
    pct = lambda x: round(100 * x, 1)
    year = [x for d in tape.days[max(0, t - 249):t + 1] if (x := tape.index["kospi"].get(d, (0, 0))[1])]
    out = {"seen": len(codes), "steps": [sum(shape[c][0] >= k for c in codes) for k in (1, 2, 3, 4)], "kospi": pct(year[-1] / max(year) - 1),  # 코스피가 1년 고점에서 내려온 정도
           "rank": {}, "top": {}, "wait": {}}
    for k, v, c, part in seen:
        s, (_, wide, ago, _) = tape.stock(c)[0], shape[c]
        n = bisect.bisect_right(s["D"], t)
        fact = [grade(v, rule), [round(p, 2) for p in part], pct(1 / high[c] - 1), pct(wide), won(num(tape.daily[tape.site[t]][c]["Close"]) * high[c])]
        if k == 4:
            out["rank"][c] = len(out["rank"]) + 1
            out["top"][c] = [out["rank"][c], was.get(c), *fact, ago, tape.days[s["D"][n - 1 - ago]], pct(s["C"][n - 1] / s["C"][n - 1 - ago] - 1)]
        else:
            out["wait"][c] = fact
    near = sorted((c for c in codes if (shape[c][3] or -1) > -.05), key=lambda c: -shape[c][3])  # 120일선이 240일선 아래 5% 안까지 올라온 종목
    out["near"] = {c: [pct(shape[c][3]), pct(1 / high[c] - 1), pct(shape[c][1])] for c in near[:20]}
    out["line"] = {c: lines(tape, t, c) for c in [*list(out["top"])[:30], *list(out["wait"])[:10]]}
    return out


def follow(tape, t, e, cost):
    """목록에 새로 오른 다음 거래일 시가에 샀을 때의 수익률(비용을 뺀 %)과 같은 동안의 코스피. 상한가로 시작해 살 수 없었으면 None"""
    a = tape.at.get(e["d"])
    if a is None or e["r"][-1] is not None:
        return e
    first = next((x for x in range(a + 1, t + 1) if tape.whole[x]), None)
    if first is None:
        return e
    path, g, h = tape.stock(e["c"])[1], 1, 1
    if not flow.can(path, first, True):
        return None
    for x in range(first, min(t, a + AFTER[-1]) + 1):
        o, day, *_ = path.get(x, (1, 1))
        g *= day / o if x == first else day
        h *= tape.bench("kospi", x, "rest" if x == first else "day")
        now = [round(100 * (g * (1 - cost / 2) ** 2 - 1), 1), round(100 * (h - 1), 1)]
        if x - a in AFTER and e["r"][AFTER.index(x - a)] is None:
            e["r"][AFTER.index(x - a)], e["k"][AFTER.index(x - a)] = now
    e["now"] = now
    return e


def advance(rec, data, daily, index, study):
    """아직 반영하지 않은 거래일을 차례로 계산한 기록을 돌려준다"""
    if rec.get("v") != VER:
        rec = {"v": VER, "last": None, "now": {}, "listed": study["listed"], "past": [{"c": c, "n": n, "d": d, "s": s, "r": [None] * 4, "k": [None] * 4} for c, n, d, s in study["past"]]}
    todo = [d for d in data["dates"] if d > (rec["last"] or "") and d >= START]
    if todo:
        tape, rule = flow.shared(data, daily, index), study["rule"]
        if not tape.whole[tape.at[todo[-1]]]:
            raise RuntimeError(f"{todo[-1]} 시세가 덜 들어왔습니다")
        model, base = read(os.path.join(RESEARCH, "flow_model.json")), highs(tape)
        for d in todo:
            t = tape.at[d]
            if tape.whole[t]:
                now = look(tape, t, model, rule, base, rec["now"].get("rank", {}))
                for c in now["top"]:
                    if t - tape.at.get(rec["listed"].get(c), -99) > FRESH:  # 앞선 20거래일 동안 목록에 없던 종목만 새로 센다
                        rec["past"].append({"c": c, "n": tape.daily[tape.site[t]][c]["Name"], "d": d, "s": now["top"][c][2], "r": [None] * 4, "k": [None] * 4})
                    rec["listed"][c] = d
                rec["listed"] = {c: x for c, x in rec["listed"].items() if t - tape.at.get(x, -99) <= FRESH}
                rec["now"] = {"d": d, **now}
            rec["last"] = d
        rec["past"] = [e for e in (follow(tape, t, e, rule["cost"]) for e in rec["past"]) if e]
        if t - base["t"] > RENEW:
            renew(tape, t, base)
    return rec


def renew(tape, t, base):
    """기준일이 사이트 시세의 창(약 1년) 밖으로 나가기 전에, t일을 기준으로 3년 최고 종가를 다시 잡아 기록에 남긴다"""
    rows = {}
    for c in tape.daily[tape.site[t]]:
        if c[-1] == "0":
            s = tape.stock(c)[0]["D"]
            p, near = peaks(tape, c, len(s), base), len(s) - bisect.bisect_right(s, t - RECENT)
            rows[c] = [x for k, r in zip(p[::2], p[1::2]) if k >= near for x in (k, float(f"{r:.5g}"))]
    write(HIGH, {"d": tape.days[t], "rows": rows}, separators=(",", ":"))


def highs(tape):
    """3년 최고 종가를 이어 셀 목록. 기록에 새로 잡아 둔 것이 있으면 그것을, 없으면 연구 자료를 쓴다"""
    base = read(HIGH if os.path.exists(HIGH) else os.path.join(RESEARCH, "low_seed.json.gz"))
    return {"t": tape.at[base["d"]], "rows": base["rows"]}


def update(data, daily, index):
    """index: {"kospi"|"kosdaq": {날짜: (시가, 종가)}}. 어느 날 종가로 계산됐는지 돌려준다"""
    load = lambda: read(RECORD) if os.path.exists(RECORD) else {}
    rec, study = load(), read(os.path.join(RESEARCH, "low.json"))
    if not data["provisional"]:  # 장중 잠정치로는 계산하지 않는다
        try:
            rec = advance(rec, data, daily, index, study)
        except Exception as e:  # 하루치를 못 해도 앞서 계산한 내용은 계속 보여주고, 다음 갱신 때 다시 한다
            print(f"::warning::저점돌파 찾기 계산을 다음 갱신으로 미룹니다: {type(e).__name__} {e}", file=sys.stderr)
            rec = load()
        finally:
            flow.made.clear()
    if rec.get("v") != VER or not rec["now"]:
        return None
    if rec != load():
        write(RECORD, rec, separators=(",", ":"))
    write(OUT, {"v": VER, "now": {k: v for k, v in rec["now"].items() if k != "rank"}, "live": START, "past": [[e["c"], e["n"], e["d"], e["s"], e["r"], e["k"], e.get("now")] for e in rec["past"][-600:]], "themes": list(study["rule"]["themes"]),
                "rule": {k: study["rule"][k] for k in ("cost",)}, "study": {k: v for k, v in study.items() if k not in ("rule", "past", "listed")}}, separators=(",", ":"))
    return rec["now"]["d"]
