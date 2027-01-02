"""저점돌파 찾기: 크게 떨어진 뒤 평균선이 정배열인 채로 한동안 횡보하다가 5일선이 20일선을 막 넘은 종목을 날마다 찾아 점수를 매긴다

- 찾는 모습: 3년 최고 종가보다 30% 넘게 아래, 60거래일 종가의 폭 40% 안, 20일선 > 120일선 > 240일선,
  그 정배열이 깨지지 않은 채 종가가 20% 폭 안에서 40거래일 넘게 횡보, 그 뒤 5일선이 20일선을 넘은 지 20거래일 안
- 횡보한 날수는 5일선이 20일선을 넘기 전날에서 거꾸로 센다. 넘은 뒤에도 정배열이 이어져야 한다
  (그만큼 횡보했지만 5일선이 아직 20일선 아래인 종목은 '기다리는 종목', 정배열이지만 횡보 기간이 모자란 종목은 '조건을 채워 가는 종목'으로 따로 보여준다)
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
VER = 2  # 기록의 방식 번호. 1은 오늘의 정배열만 보고, 횡보하는 동안 정배열이었는지는 확인하지 않았다
START = "2026-12-30"  # 이날 종가로 처음 목록을 만든다. 그 전의 종목은 연구에서 계산한 것이다
FALL, WIDTH, BAND, LONG, FRESH, YEARS3 = .30, .40, .20, 40, 20, 750
AFTER = (20, 60, 120, 250)  # 수익률을 남기는 거래일
RENEW, RECENT = 120, 100  # 3년 최고 종가를 다시 잡는 간격, 사이트 시세로 늘 알 수 있어 적지 않는 최근 거래일
CHART, SHOW = 120, (30, 10, 20)  # 그래프에 그리는 거래일, 그래프를 만드는 종목 수(후보, 기다리는 종목, 조건을 채워 가는 종목)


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
    [조건을 몇 개 채웠나, 5일선이 20일선을 넘은 지 며칠(아래면 None), 정배열인 채 횡보한 날수, 그동안의 폭, 거꾸로 세기 시작한 날이 며칠 전인지]
    조건: 1 크게 떨어짐, 2 횡보, 3 오늘 정배열, 4 정배열인 채 20% 폭 안에서 40거래일 넘게 횡보, 5 그 뒤 5일선이 20일선을 넘은 지 20거래일 안"""
    n, step = len(C), 0 if 1 / high - 1 > -FALL else 1 if max(C[-60:]) / min(C[-60:]) - 1 > WIDTH or len(C) < 240 else 2
    sums = [0., *accumulate(C)]
    ma = lambda k, i: (sums[i] - sums[i - k]) / k
    even = lambda i: i >= 240 and ma(20, i) > ma(120, i) > ma(240, i)
    if step < 2 or not even(n):
        return [step, None, 0, 0., 0]

    def calm(ago):
        hi, lo, k = 0, 1e18, 0
        while even(n - ago - k):
            x = C[n - ago - k - 1]
            if max(hi, x) / min(lo, x) - 1 > BAND:
                break
            hi, lo, k = max(hi, x), min(lo, x), k + 1
        return [k, hi / lo - 1 if k else 0., ago]
    ago = 0  # 5일선이 20일선 위에 있는 날수
    while ago < n - 21 and ma(5, n - ago) > ma(20, n - ago):
        ago += 1
    best = calm(ago)
    if best[0] < LONG or not all(even(n - k) for k in range(ago)):
        return [3, ago - 1 if ago else None, *calm(0)]  # 기간이 모자라거나, 돌파한 뒤에야 정배열이 된 종목은 오늘까지의 횡보를 센다
    return [4 + (0 < ago <= FRESH + 1), ago - 1 if ago else None, *best]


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


def closes(tape, c, t, base):
    """t일까지의 종가와, 그 앞에 연구 자료에서 이어 붙인 날수"""
    s = tape.stock(c)[0]
    old = [x * s["C"][0] for x in base["old"].get(c, [])]
    return old + s["C"][:bisect.bisect_right(s["D"], t)], len(old)


def lines(tape, t, c, base):
    """최근 120거래일의 [종가, 5일선, 20일선, 120일선, 240일선]. 지금 주가에 맞춘 원 단위, 셀 수 없는 날은 null"""
    (C, more), D = closes(tape, c, t, base), tape.stock(c)[0]["D"]
    sums = [0., *accumulate(C)]
    unit = num(tape.daily[tape.site[t]][c]["Close"]) / C[-1]
    out = []
    for x in range(t - CHART + 1, t + 1):
        n = bisect.bisect_right(D, x) + more
        row = [unit * (sums[n] - sums[n - k]) / k if n >= k else None for k in (1, 5, 20, 120, 240)]
        out.append([p and won(p) for p in row])
    return out


def look(tape, near, d, model, rule, base, was):
    """d일 종가로 만든 목록. near: 세력찾기와 함께 쓰는 시세, was: 하루 전 순위"""
    f, q, total, _ = flow.marks(near, near.at[d], model)
    codes, high, shape, t = list(f), {}, {}, tape.at[d]
    for c in codes:
        C, more = closes(tape, c, t, base)
        high[c] = peaks(tape, c, len(C) - more, base)[-1]
        shape[c] = stage(C, high[c])
    q = q | {"h750": flow.place([1 / high[c] - 1 for c in codes])}
    seen = []
    for i, c in enumerate(codes):
        if shape[c][0] == 5 or shape[c][0] == 4 and shape[c][1] is None:  # 넘은 지 20거래일이 지난 종목은 뺀다
            v, part = points({k: x[i] for k, x in q.items()}, total[i], rule)
            seen.append((shape[c][0], v, c, part))
    seen.sort(key=lambda x: (-x[0], -x[1], x[2]))
    pct = lambda x: round(100 * x, 1)
    year = [x for k in tape.days[max(0, t - 249):t + 1] if (x := tape.index["kospi"].get(k, (0, 0))[1])]
    out = {"seen": len(codes), "steps": [sum(shape[c][0] >= k for c in codes) for k in range(1, 6)], "kospi": pct(year[-1] / max(year) - 1),  # 코스피가 1년 고점에서 내려온 정도
           "rank": {}, "top": {}, "wait": {}}

    def fact(c):
        """[원래 주가(3년 최고 종가)보다 얼마나 아래인지, 원래 주가, 정배열인 채 횡보한 날수, 그동안의 폭, 그 첫날]"""
        D, (_, _, days, wide, ago) = tape.stock(c)[0]["D"], shape[c]
        return [pct(1 / high[c] - 1), won(num(tape.daily[tape.site[t]][c]["Close"]) * high[c]), days, pct(wide), tape.days[D[max(0, bisect.bisect_right(D, t) - ago - days)]]]
    for k, v, c, part in seen:
        mine = [grade(v, rule), [round(p, 2) for p in part], *fact(c)]
        if k == 5:
            s, ago = tape.stock(c)[0], shape[c][1]
            n = bisect.bisect_right(s["D"], t)
            out["rank"][c] = len(out["rank"]) + 1
            out["top"][c] = [out["rank"][c], was.get(c), *mine, ago, tape.days[s["D"][n - 1 - ago]], pct(s["C"][n - 1] / s["C"][n - 1 - ago] - 1)]
        else:
            out["wait"][c] = mine
    grow = sorted((c for c in codes if shape[c][0] == 3), key=lambda c: (-shape[c][2], c))
    out["grow"] = {c: [*fact(c), int(shape[c][1] is not None)] for c in grow[:SHOW[2]]}  # 끝은 5일선이 이미 20일선 위인지
    out["line"] = {c: lines(tape, t, c, base) for k, n in zip(("top", "wait", "grow"), SHOW) for c in list(out[k])[:n]}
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


def advance(rec, data, daily, index, study, long):
    """아직 반영하지 않은 거래일을 차례로 계산한 기록을 돌려준다"""
    if rec.get("v") != VER:
        rec = {"v": VER, "last": None, "now": {}, "listed": study["listed"], "past": [{"c": c, "n": n, "d": d, "s": s, "r": [None] * 4, "k": [None] * 4} for c, n, d, s in study["past"]]}
    todo = [d for d in data["dates"] if d > (rec["last"] or "") and d >= START]
    if todo:
        near, rule = flow.shared(data, daily, index), study["rule"]
        tape = flow.Tape(*long, read(os.path.join(RESEARCH, "flow_seed.json.gz")), index) if long else near
        if not tape.whole[tape.at[todo[-1]]]:
            raise RuntimeError(f"{todo[-1]} 시세가 덜 들어왔습니다")
        model, base = read(os.path.join(RESEARCH, "flow_model.json")), highs(tape)
        for d in todo:
            t = tape.at[d]
            if tape.whole[t]:
                now = look(tape, near, d, model, rule, base, rec["now"].get("rank", {}))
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
            rows[c] = [x for k, r in zip(p[::2], p[1::2]) if k >= near for x in (k, float(f"{r:.7g}"))]
    write(HIGH, {"d": tape.days[t], "rows": rows}, separators=(",", ":"))


def highs(tape):
    """3년 최고 종가를 이어 셀 목록. 기록에 새로 잡아 둔 것이 있으면 그것을, 없으면 연구 자료를 쓴다. old: 시세의 첫날보다 앞선 종가(첫 종가의 몇 배)"""
    seed = read(os.path.join(RESEARCH, "low_seed.json.gz"))
    base = read(HIGH) if os.path.exists(HIGH) else seed
    return {"t": tape.at[base["d"]], "rows": base["rows"], "old": seed["old"] if tape.days[0] == seed["from"] else {}}


def update(data, daily, index, long=None):
    """index: {"kospi"|"kosdaq": {날짜: (시가, 종가)}}, long: 240일선의 순서를 몇 달 거슬러 볼 더 긴 시세 (data, daily). 없으면 data와 daily로 충분한 것이다.
    어느 날 종가로 계산됐는지 돌려준다"""
    load = lambda: read(RECORD) if os.path.exists(RECORD) else {}
    rec, study = load(), read(os.path.join(RESEARCH, "low.json"))
    if not data["provisional"]:  # 장중 잠정치로는 계산하지 않는다
        try:
            rec = advance(rec, data, daily, index, study, long)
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
                "rule": {"cost": study["rule"]["cost"], "long": LONG}, "study": {k: v for k, v in study.items() if k not in ("rule", "past", "listed")}}, separators=(",", ":"))
    return rec["now"]["d"]
