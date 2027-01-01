#!/usr/bin/env python3
"""다음 거래일 아침에 살 종목과 팔 종목, 1~5위를 텔레그램으로 보낸다 (GitHub Actions에서 배포한 뒤 실행, 추가 설치 불필요)

- 저장소 비밀값 TELEGRAM_TOKEN에 봇 토큰을 넣으면 켜진다. 없으면 아무것도 하지 않는다
- 받는 사람은 봇에게 말을 건 사람이다. 저장소가 공개라서 대화 번호는 토큰으로 가려서 record/telegram.json에 적어 둔다
- 추세 후보찾기(picks.json)와 세력찾기(flow.json)를 한 통에 담는다. 한쪽 계산이 늦으면 된 쪽부터 보내고, 늦은 쪽은 계산되는 대로 따로 보낸다
- 같은 날의 내용은 한 번만 보낸다. 공식이 바뀌면 바뀐 목록을 다시 보낸다. 보내지 못하면 다음 갱신 때 다시 보내고, 그 사이 거른 날이 있으면 바뀐 내용을 함께 적는다
"""
import datetime as dt
import hmac
import html
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from decimal import ROUND_HALF_UP, Decimal

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(HERE, "record", "telegram.json")
API = "https://api.telegram.org"
SEG = (("k200", "코스피200"), ("q150", "코스닥150"))


def read(*path):
    with open(os.path.join(HERE, *path), encoding="utf-8") as f:
        return json.load(f)


# ── 텔레그램 ──

def call(token, method, **params):
    """토큰이 주소에 들어가므로 실행 기록에는 주소를 남기지 않는다"""
    req = urllib.request.Request(f"{API}/bot{token}/{method}", json.dumps(params).encode(), {"Content-Type": "application/json"})
    for wait in (3, 15, None):
        try:
            with urllib.request.urlopen(req, timeout=40) as r:
                return json.load(r)["result"]
        except urllib.error.HTTPError as e:
            try:
                why = json.load(e)["description"]
            except (ValueError, KeyError):
                why = f"HTTP {e.code}"
            if e.code != 429 and e.code < 500:  # 다시 보내도 똑같이 실패하는 오류
                break
        except (OSError, ValueError, KeyError) as e:
            why = type(e).__name__
        if wait:
            time.sleep(wait)
    raise RuntimeError(f"{method}: {why}")


def mask(token, nonce, raw):
    return bytes(a ^ b for a, b in zip(raw, hmac.new(token.encode(), nonce, "sha256").digest()))


def hide(token, chat):
    """대화 번호를 토큰 없이는 알 수 없게 가린다"""
    nonce = os.urandom(16)
    return (nonce + mask(token, nonce, str(chat).encode().ljust(24) + bytes(8))).hex()


def reveal(token, text):
    """hide()를 되돌린다. 적어 둔 것이 없거나 깨졌거나 토큰이 바뀌었으면 None"""
    try:
        raw = bytes.fromhex(text or "")
    except ValueError:
        return None
    out = mask(token, raw[:16], raw[16:])
    return int(out[:24]) if len(out) == 32 and out[24:] == bytes(8) else None


def find(token):
    """봇에게 가장 최근에 말을 건 사람의 대화 번호. 텔레그램은 하루 안의 말만 알려 준다"""
    news = call(token, "getUpdates", allowed_updates=["message"], timeout=25)  # 새 말이 없으면 25초까지 기다린다
    chats = [u["message"]["chat"] for u in news if "message" in u]
    return next((c["id"] for c in reversed(chats) if c["type"] == "private"), None)


# ── 메시지 ──

def pc(v, unit="%"):
    """사이트(site/index.html의 pc)와 같은 모양과 반올림"""
    size = Decimal(abs(v)).quantize(Decimal("0.1"), ROUND_HALF_UP)
    return ("+" if v > 0 else "−" if v < 0 else "") + f"{size}{unit}"


def r1(v):
    return math.floor(v * 10 + .5) / 10


def md(d):
    return f"{int(d[5:7])}/{int(d[8:])}"


def newyear(day):
    """다음 거래일이 새해 첫 거래일인지. 거래소는 그해의 마지막 평일에 쉰다"""
    day = dt.date.fromisoformat(day)
    end, day = dt.date(day.year, 12, 31), day + dt.timedelta(1)
    while end.weekday() > 4:
        end -= dt.timedelta(1)
    while day.weekday() > 4:
        day += dt.timedelta(1)
    return day >= end


def boards(picks, flow):
    """두 후보찾기를 같은 모양으로: [(이름, 오늘의 표, 등수 {종목: 몇 위}, 날마다의 기록, 성적, 성적과 견줄 지수)]"""
    rank = lambda table: {c: a[0] for c, a in table.items()}
    out = [(f"추세 {t}", picks["now"][k], rank(picks["now"][k]["all"]), picks["seg"][k]["log"], picks["seg"][k]["nav"], ("지수",)) for k, t in SEG] if picks else []
    return out + ([("세력찾기", flow["now"], rank(flow["now"]["top"]), flow["log"], flow["nav"], ("코스피", "코스닥"))] if flow else [])


def stuck(data):
    """거래가 멈춘 종목인지 보는 함수. 마지막 날 거래가 없었거나 시세에서 사라진 종목이다"""
    alive = {s[0] for s in data["stocks"] if not s[4] & 8}
    return lambda c: c not in alive


def twice(picks, flow, name):
    """두 후보찾기에 함께 있는 종목에서 헷갈리기 쉬운 점. 같은 날의 표끼리만 견준다"""
    if not picks or not flow or picks["now"]["d"] != flow["now"]["d"]:
        return []
    sets = lambda *q: [{c for x in q for c in x[k]} for k in ("in", "out", "at")]
    (a_in, a_out, a), (b_in, b_out, b) = sets(*(picks["now"][k] for k, _ in SEG)), sets(flow["now"])
    a, b = (a | a_in) - a_out, (b | b_in) - b_out  # 다음 아침 뒤에 가지고 있을 종목
    rows = [f"{name(c)}: 세력찾기에서는 계속 가지고 있습니다. 추세 후보찾기로 산 만큼만 파세요." for c in sorted(a_out & b)]
    rows += [f"{name(c)}: 추세 후보찾기에서는 계속 가지고 있습니다. 세력찾기로 산 만큼만 파세요." for c in sorted(b_out & a)]
    return rows + [f"{name(c)}: 추세 후보찾기와 세력찾기에 모두 있습니다. 둘 다 따라 사면 한 종목의 비중이 커집니다." for c in sorted((a_in | b_in) & a & b)]


def message(data, picks=None, flow=None, sent=("", ""), site="", hello="", late="", other=None):
    """텔레그램에 보낼 글(HTML)의 목록. 보통 한 통이고, 한 통에 담기 어려우면 나눈다. 이번에 보내지 않는 쪽은 None
    sent: 두 후보찾기를 마지막으로 보낸 날, late: 계산이 늦은 쪽의 이름, other: 이번에 보내지 않는 쪽의 표(겹치는 종목을 찾는 데만 쓴다)"""
    day, n = (picks or flow)["now"]["d"], picks["n"] if picks else flow["rule"]["n"]
    names, t = {s[0]: s[1] for s in data["stocks"]}, data["dates"].index(day)
    close, halted = {s[0]: s[14][t] for s in data["stocks"]}, stuck(data)
    table = boards(picks, flow)
    first = all(not q["at"] for _, q, *_ in table)  # 아직 하나도 사지 않았을 때

    def name(c):
        return html.escape(names.get(c, c), quote=False)

    def todo(e):
        sell = [c for c in e["out"] if not halted(c)]
        return " / ".join(f"{w} " + ", ".join(f"<b>{name(c)}</b>" for c in cs) for w, cs in (("매수", e["in"]), ("매도", sell)) if cs) or "사고팔 종목 없음"
    top = [hello, ""] if hello else []
    top.append(f"<b>{md(day)}({'월화수목금토일'[dt.date.fromisoformat(day).weekday()]}) 종가 기준, 다음 거래일 아침에 할 일</b>")
    if first:
        top.append(f"처음 사는 날입니다. {'목록마다 ' if len(table) > 1 else ''}1~{n}위를 같은 금액씩 삽니다.")
    parts = [top]
    for title, q, rank, log, nav, index in table:
        trend, since = title != "세력찾기", sent[title == "세력찾기"]
        order = sorted((c for c in rank if rank[c] == int(rank[c])), key=rank.get)
        new = [e for e in log[-5:] if e["d"] > since] if since else log[-1:]
        if not first:
            top += [f"{title}{f' {md(e['d'])}' if len(new) > 1 else ''}: {todo(e)}" for e in new]

        def place(c, way=""):  # 회사 크기나 거래대금이 기준 아래로 줄어든 종목은 점수로 어림한 등수다 (27.5면 28위쯤)
            return f"{rank[c]}위{way and '로' + way}" if c in order else f"{math.ceil(rank[c])}위쯤{way and '으로' + way}"

        def result(c):
            a = q["at"][c]
            return f"{pc(a[1])} / {pc(r1(a[1] - a[2]), '%p')}"

        def line(c):
            v = q["at"].get(c)
            mark = "🆕" if not v else "🔴" if r1(v[1] - v[2]) > 0 else "🔵" if r1(v[1] - v[2]) < 0 else "⚪"
            head = f"{mark} {rank[c]}. " if trend or not v else f"{mark} "
            tail = f" {result(c)}" if v else f" 매수, 종가 {close[c]:,}원" if close.get(c) else " 매수"
            return head + name(c) + (" ⚠️" if trend and c in picks["now"]["risk"] else "") + tail + (f", {place(c)}" if v and not trend and c in rank else "")

        def gone(c):
            return f"거래정지 {name(c)} {result(c)}, 다시 거래되는 날 아침에 매도" if halted(c) else f"매도 {name(c)} {result(c)}, {place(c, ' 밀림') if c in rank else '순위에서 빠짐'}"
        if trend or not q["at"]:
            show = order[:n]
            part = [f"<b>{title} 1~{n}위</b>"] + (["<i>산 뒤 등락률 / 지수 대비</i>"] if any(c in q["at"] for c in show) else [])
        else:  # 세력찾기는 산 종목을 100위까지 그대로 두므로 가지고 있는 종목을 보여준다
            show = sorted((c for c in q["at"] if c not in q["out"]), key=lambda c: rank.get(c, 9999)) + q["in"]
            part = [f"<b>{title}</b>", f"<i>산 뒤 등락률 / 지수 대비, 지금 순위 ({flow['rule']['out']}위 밖이면 매도)</i>"]
        part += [line(c) for c in show] + [gone(c) for c in q["out"]]
        if trend:
            part.append("다음 순위: " + ", ".join(f"{rank[c]} {name(c)}" for c in [c for c in order[n:] if c not in q["out"]][:3]))
        elif q["at"]:
            part.append(f"오늘 1~{n}위: " + ", ".join(name(c) for c in order[:n]))
        if len(nav) > 1:
            start, before, last = nav[0], *nav[-2:]
            pace = lambda x, i: pc(r1(last[i] / x[i] * 100 - 100))
            grow = [f"{when} {pace(x, 1)}({', '.join(f'{k} {pace(x, i + 2)}' for i, k in enumerate(index))})"
                    for when, x in (("하루", before), (f"{md(nav[1][0])}부터", start)) if when != "하루" or before is not start]
            part.append("성적: " + ", ".join(grow))
        parts.append(part)
    if late:
        top.append(f"{late}: 계산이 늦어지고 있습니다. 되는 대로 따로 보내 드립니다.")
    if any(q["in"] or any(not halted(c) for c in q["out"]) for _, q, *_ in table):
        top.append("아침 시가 기준입니다." + (" 새해 첫 거래일은 한 시간 늦은 오전 10시에 열립니다." if newyear(day) else "") + ("" if first else " 판 돈으로 같은 목록의 새 종목을 삽니다."))
    parts.append(twice(picks or other, flow or other, name))
    used = "".join("".join(p) for p in parts)
    legend = ", ".join(f"{m} {t}" for m, t in (("🔴", "지수보다 더 오름"), ("🔵", "덜 오름"), ("⚠️", "변동이나 거래가 과열")) if m in used)
    links = ", ".join(f'<a href="{site}#{k}">{t}</a>' for p, k, t in ((picks, "picks", "추세 후보찾기"), (flow, "flow", "세력찾기")) if p)
    parts.append([*([legend] if legend else []), f"사이트에서 자세히 보기: {links}"])
    texts = []
    for text in ("\n".join(p) for p in parts if p):
        if texts and len(f"{texts[-1]}\n\n{text}".encode("utf-16-le")) // 2 <= 4096:  # 텔레그램은 한 통에 4,096자까지 받는다
            texts[-1] += f"\n\n{text}"
        else:
            texts.append(text)
    return texts


def main():
    found = re.search(r"\d{6,}:[\w-]{30,}", os.environ.get("TELEGRAM_TOKEN", ""), re.ASCII)
    if not found:
        return print("::warning::TELEGRAM_TOKEN이 봇 토큰 모양이 아닙니다" if os.environ.get("TELEGRAM_TOKEN") else "텔레그램 설정이 없어 보내지 않습니다")

    def table(*path):
        try:
            return read(*path)
        except (OSError, ValueError):
            return {}
    token, state, picks, flow = found.group(), table(STATE), table("site", "picks.json"), table("site", "flow.json")
    # 마지막으로 보낸 날과 이번 순위의 날: 추세 후보찾기, 세력찾기
    sent, days = (state.get("sent", ""), state.get("flow", "")), [p["now"]["d"] if p else "" for p in (picks, flow)]
    day, chat = max(days), reveal(token, state.get("to"))
    if not day:
        return print("::warning::순위 파일이 없어 보내지 않습니다")
    hello, again = not chat, os.environ.get("RESEND") == "1"
    new = [bool(p and s) and state.get(k, old) != p["v"] for p, s, k, old in zip((picks, flow), sent, ("v", "fv"), (5, 1))]  # 방식이 바뀌었나
    go = [d == day and (d > s or hello or again or why) for d, s, why in zip(days, sent, new)]
    if hello:
        chat = find(token)
        if not chat:
            return print("::warning::봇에게 말을 건 사람이 없습니다. 텔레그램에서 봇을 열고 '시작'을 누른 뒤 다시 실행해 주세요")
    elif not any(go):
        return print(f"텔레그램: {day} 내용은 이미 보냈습니다")
    hour = dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).hour
    quiet = not (hello or 7 <= hour < 23)  # 밤에 보내게 되면 소리 없이
    both = ("추세 후보찾기", "세력찾기")

    def write():
        rules = "추세 후보찾기는 1~5위에 들면 사고 6위 아래로 밀리면 팝니다. 세력찾기는 1~5위를 사서 100위 밖으로 밀리면 팔고, 그날의 1~5위로 다시 채웁니다."
        intro = [f"연결됐습니다. 거래일마다 순위가 새로 계산되면 이렇게 보내 드립니다. {rules}"] if hello else []
        if go[0] and new[0] and not hello:
            intro.append("추천 공식이 바뀌어 순위를 다시 보냅니다. 앞서 보낸 목록 대신 이 목록을 보세요. 이제 시장이 좋으면 최근 강한 종목을, 나쁘면 최근 눌린 종목을 조금 더 높게 봅니다.")
        if go[1] and new[1] and not hello:
            intro.append("세력찾기를 앞서 쓰던 방식으로 되돌렸습니다. 급등 가능성 순위로 보낸 종목 대신 이 목록을 보세요. "
                         "1~5위를 사서 100위 밖으로 밀리면 팔고, 그날의 1~5위로 다시 채웁니다."
                         + ("" if go[0] else "\n추세 후보찾기 목록은 앞서 보낸 그대로입니다. 두 방법은 돈을 따로 나눠 두세요."))
        if go[1] and not sent[1] and not hello:
            intro.append(f"세력찾기의 살 종목과 팔 종목도 이제부터 함께 보내 드립니다. {'' if go[0] else '앞서 보낸 추세 후보찾기 목록은 그대로입니다. '}두 방법은 돈을 따로 나눠 두세요.\n{rules}")
        late = ", ".join(t for t, d in zip(both, days) if d < day)
        return message(table("site", "data.json"), picks if go[0] else None, flow if go[1] else None, [s if s < d else "" for s, d in zip(sent, days)],
                       os.environ.get("SITE", ""), "\n".join(intro), late, flow if go[0] else picks)
    try:
        texts = write()
    except Exception as e:  # 세력찾기 표에 뜻밖의 값이 있어도 추세 후보찾기는 보낸다
        if not all(go):
            raise
        print(f"::warning::세력찾기를 빼고 보냅니다: {type(e).__name__} {e}", file=sys.stderr)
        go[1], days[1], flow = False, "", None
        texts = write()
    for text in texts:
        call(token, "sendMessage", chat_id=chat, text=text, parse_mode="HTML",
             link_preview_options={"is_disabled": True}, disable_notification=quiet)
    state["to"] = hide(token, chat) if hello else state["to"]
    if go[0]:
        state |= {"sent": day, "v": picks["v"]}
    if go[1]:
        state |= {"flow": day, "fv": flow["v"]}
    with open(STATE, "w", encoding="utf-8") as f:
        json.dump(state, f)
    print(f"텔레그램: {day} 내용을 보냈습니다 ({', '.join(t for t, x in zip(both, go) if x)})")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        sys.exit(f"::warning::텔레그램으로 보내지 못했습니다. 다음 갱신 때 다시 보냅니다: {e}")
