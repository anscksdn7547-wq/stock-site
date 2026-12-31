#!/usr/bin/env python3
"""그날의 추천 후보와 바뀐 내용을 텔레그램으로 보낸다 (GitHub Actions에서 배포한 뒤 실행, 추가 설치 불필요)

- 저장소 비밀값 TELEGRAM_TOKEN에 봇 토큰을 넣으면 켜진다. 없으면 아무것도 하지 않는다
- 받는 사람은 봇에게 말을 건 사람이다. 저장소가 공개라서 대화 번호는 토큰으로 가려서 record/telegram.json에 적어 둔다
- 같은 날의 후보는 한 번만 보낸다. 보내지 못하면 다음 갱신 때 다시 보내고, 그 사이 거른 날이 있으면 바뀐 내용을 함께 적는다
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


def message(picks, data, sent="", site="", hello=""):
    """텔레그램에 보낼 글(HTML)의 목록. 보통 한 통이고, 한 통에 담기 어려우면 시장별로 나눈다. sent: 마지막으로 보낸 날"""
    now, day = picks["now"], picks["now"]["d"]
    names = {s[0]: s[1] for s in data["stocks"]}

    def name(c):
        return html.escape(names.get(c, c), quote=False)

    def change(e):
        return " / ".join(f"{w} " + ", ".join(f"<b>{name(c)}</b>" for c in cs) for w, cs in (("새로", e["in"]), ("빠짐", e["out"])) if cs) \
            or "들어오고 빠진 종목 없음"
    top = [hello, ""] if hello else []
    top.append(f"<b>{md(day)}({'월화수목금토일'[dt.date.fromisoformat(day).weekday()]}) 종가 기준 추천 후보</b>")
    parts = [top]
    for k, title in SEG:
        q, seg = now[k], picks["seg"][k]
        rank = {c: a[0] for c, a in q["all"].items()}
        new = [e for e in seg["log"][-5:] if e["d"] > sent] if sent else seg["log"][-1:]
        top += [f"{title}{f' {md(e['d'])}' if len(new) > 1 else ''}: {change(e)}" for e in new]
        have = sorted([*(c for c in q["at"] if c not in q["out"]), *q["in"]], key=lambda c: rank.get(c, 999))

        def result(c):
            """추천 뒤 등락률과 지수 대비. 공식을 확정한 날에는 아직 잴 것이 없다"""
            a = q["at"].get(c)
            return (pc(a[1]), r1(a[1] - a[2])) if a and day != picks["live"] else None

        def line(c):
            r = result(c)
            mark = "🆕 " if c in q["in"] else "" if not r else "🔴 " if r[1] > 0 else "🔵 " if r[1] < 0 else "⚪ "
            return f"{mark}{rank.get(c, '–')}. {name(c)}" + (" ⚠️" if c in now["risk"] else "") + (f" {r[0]} / {pc(r[1], '%p')}" if r else "")
        part = [f"<b>{title} 후보 {len(have)}종목</b>"]
        if any(result(c) for c in have):
            part.append("<i>추천 뒤 등락률 / 지수 대비</i>")
        part += [line(c) for c in have]
        if q["out"]:
            part.append("빠지는 종목: " + ", ".join(name(c) + (f" {r[0]} / {pc(r[1], '%p')}" if (r := result(c)) else "") for c in q["out"]))
        moved = [f"{name(c)} {q['all'][c][1]}→{rank[c]}위" for c in have if c in rank and c not in q["in"] and abs((q["all"][c][1] or rank[c]) - rank[c]) >= 5]
        if moved:
            part.append("순위가 크게 바뀐 종목: " + ", ".join(moved))
        part.append("비중: " + ", ".join([*(f"{name(c)} {r1(w):g}%" for c, w in q["core"].items()), f"후보마다 {r1(q['each']):g}%"]))
        if len(seg["nav"]) > 1:
            first, before, last = seg["nav"][0], *seg["nav"][-2:]
            grow = [f"{when} {pc(r1(last[1] / x[1] * 100 - 100))}(지수 {pc(r1(last[2] / x[2] * 100 - 100))})"
                    for when, x in (("하루", before), (f"{md(first[0])}부터", first)) if when != "하루" or before is not first]
            part.append("성적: " + ", ".join(grow))
        parts.append(part)
    top.append("다음 거래일 시가부터 적용합니다.")
    used = "".join("".join(p) for p in parts)
    legend = ", ".join(f"{m} {t}" for m, t in (("🔴", "지수보다 더 오름"), ("🔵", "덜 오름"), ("⚠️", "변동이나 거래가 과열")) if m in used)
    parts.append([*([legend] if legend else []), f'<a href="{site}#picks">사이트에서 자세히 보기</a>'])
    texts = ["\n".join(p) for p in parts]
    whole = "\n\n".join(texts)
    return [whole] if len(whole.encode("utf-16-le")) // 2 <= 4096 else texts  # 텔레그램은 한 통에 4,096자까지 받는다


def main():
    found = re.search(r"\d{6,}:[\w-]{30,}", os.environ.get("TELEGRAM_TOKEN", ""), re.ASCII)
    if not found:
        return print("::warning::TELEGRAM_TOKEN이 봇 토큰 모양이 아닙니다" if os.environ.get("TELEGRAM_TOKEN") else "텔레그램 설정이 없어 보내지 않습니다")
    token, picks = found.group(), read("site", "picks.json")
    try:
        state = read(STATE)
    except (OSError, ValueError):
        state = {}
    day, sent, chat = picks["now"]["d"], state.get("sent", ""), reveal(token, state.get("to"))
    hello, again = not chat, os.environ.get("RESEND") == "1"
    if hello:
        chat = find(token)
        if not chat:
            return print("::warning::봇에게 말을 건 사람이 없습니다. 텔레그램에서 봇을 열고 '시작'을 누른 뒤 다시 실행해 주세요")
    elif day <= sent and not again:
        return print(f"텔레그램: {day} 후보는 이미 보냈습니다")
    hour = dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).hour
    quiet = not (hello or again or 7 <= hour < 23)  # 갱신이 늦어 밤에 보내게 되면 소리 없이
    intro = f"연결됐습니다. 거래일마다 후보가 새로 계산되면 이렇게 보내 드립니다. {picks['in']}위 안에 들면 새 후보가 되고 {picks['out']}위 밖으로 밀리면 빠집니다."
    for text in message(picks, read("site", "data.json"), sent if sent < day else "", os.environ.get("SITE", ""), intro if hello else ""):
        call(token, "sendMessage", chat_id=chat, text=text, parse_mode="HTML",
             link_preview_options={"is_disabled": True}, disable_notification=quiet)
    with open(STATE, "w", encoding="utf-8") as f:
        json.dump({"sent": day, "to": hide(token, chat) if hello else state["to"]}, f)
    print(f"텔레그램: {day} 후보를 보냈습니다")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        sys.exit(f"::warning::텔레그램으로 보내지 못했습니다. 다음 갱신 때 다시 보냅니다: {e}")
