#!/usr/bin/env python3
"""추세 후보찾기나 세력찾기에 사고팔 종목이 있는 날 아침, 장이 열리기 한 시간 전에 텔레그램으로 다시 알린다 (GitHub Actions에서 실행, 추가 설치 불필요)

GitHub의 예약 실행은 몇 시간씩 늦거나 건너뛰어 아침 시각에 맞출 수 없다. 그래서 저녁 알림을 보내자마자 시작해 아침까지 이어 간다.
작업 하나는 6시간까지만 돌 수 있어, 많이 남았으면 저장소 설정의 환경 wait에 걸어 둔 시간만큼 쉬었다가 처음부터 다시 시작한다.

- python3 morning.py plan: 다음에 할 일을 정한다. none 보낼 것이 없음, later 많이 남음, send 기다렸다가 보냄
- python3 morning.py send: 장이 열리기 한 시간 전까지 기다렸다가 보내고 record/morning.json에 날짜를 남긴다. TEST=1이면 미리 보기를 바로 보낸다
"""
import datetime as dt
import html
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

import notify as n

KST = dt.timezone(dt.timedelta(hours=9))
SITE, TEST = os.environ.get("SITE", ""), os.environ.get("TEST") == "1"
STATE = os.path.join(n.HERE, "record", "morning.json")
LEAD = 60  # 장이 열리기 몇 분 전에 보내나
REACH = 350  # 이 시간(분) 안이면 켜 둔 채로 기다린다. 환경 wait의 대기 시간(300분)보다 길어야 때를 놓치지 않는다
# 주말이 아닌 휴장일(월일): 공휴일, 대체공휴일, 선거일, 노동절, 연말 휴장일. 임시공휴일이 생기면 더한다
CLOSED = {2027: "0101 0208 0209 0301 0503 0505 0513 0719 0816 0914 0915 0916 1004 1011 1227 1231",
          2028: "0126 0127 0128 0301 0412 0501 0502 0505 0606 0717 0815 1002 1003 1004 1005 1009 1225 1229",
          2029: "0101 0212 0213 0214 0301 0501 0507 0521 0606 0717 0815 0921 0924 1003 1009 1225 1231",
          2030: "0101 0204 0205 0301 0327 0501 0506 0509 0606 0612 0717 0815 0911 0912 0913 1003 1009 1225 1231"}
LATE = ("2027-11-18",)  # 수능일. 새해 첫 거래일처럼 한 시간 늦게 연다


# ── 장이 열리는 때 ──

def closed(day):
    return day.weekday() > 4 or f"{day:%m%d}" in CLOSED.get(day.year, "0101 0301 0501 0505 0606 0717 0815 1003 1009 1225 1231")


def opens(day):
    """그날 장이 열리는 시각. 쉬는 날이면 None"""
    if closed(day):
        return None
    first = day.month == 1 and all(closed(day.replace(day=i)) for i in range(1, day.day))  # 새해 첫 거래일
    return dt.datetime.combine(day, dt.time(10 if first or str(day) in LATE else 9), KST)


def upcoming(now):
    """다음에 장이 열리는 때. 3분도 안 남았으면 그다음 거래일로 본다"""
    day = now.date()
    while not (at := opens(day)) or now > at - dt.timedelta(minutes=3):
        day += dt.timedelta(1)
    return at


# ── 보낼 것이 있나 ──

def load(name):
    for wait in (5, 20, None):
        try:
            with urllib.request.urlopen(f"{SITE}{name}?t={time.time()}", timeout=40) as r:
                return json.load(r)
        except (OSError, ValueError):
            if not wait:
                raise
            time.sleep(wait)


def due(now):
    """(다음에 장이 열리는 때, 추세 후보찾기, 세력찾기, 시세). 계산이 늦은 쪽은 None. 다음 아침에 알릴 것이 없으면 까닭을 적고 None"""
    at, site, data = upcoming(now), load("version.json"), load("data.json")

    def last(name):  # 지난 순위로 보내면 이미 사고판 것을 또 사고팔게 되므로 마지막 날의 순위만 쓴다
        try:
            p = load(name)
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            return None
        return p if p["now"]["d"] == site["last"] else None
    lists = [last("picks.json"), last("flow.json")]
    before = at.date() - dt.timedelta(1)
    while closed(before):
        before -= dt.timedelta(1)
    try:
        sent = n.read(STATE)["sent"]
    except (OSError, ValueError, KeyError):
        sent = ""
    if site["provisional"] or (site["settled"] or "") < str(before) or not any(lists):
        why = f"{before} 종가로 정한 순위가 아직 없습니다"
    elif not any(q["in"] or sells(q, data) for _, q, *_ in n.boards(*lists)):
        why = "사고팔 종목이 없습니다"
    elif sent == str(at.date()) and not TEST:
        why = "이미 보냈습니다"
    else:
        return at, *lists, data
    print(f"아침 알림 {at:%m-%d %H:%M} 개장: {why}")


def sells(q, data):
    """오늘 아침에 팔 수 있는 종목. 거래가 멈춘 종목은 뺀다"""
    halted = n.stuck(data)
    return [c for c in q["out"] if not halted(c)]


def message(at, picks, flow, data):
    table, day = n.boards(picks, flow), f"{at.month}/{at.day}({'월화수목금토일'[at.weekday()]})"
    t = data["dates"].index((picks or flow)["now"]["d"])
    info = {s[0]: (html.escape(s[1], quote=False), s[14][t]) for s in data["stocks"]}
    name = lambda c: info.get(c, (c, 0))[0]
    first, sell = all(not q["at"] for _, q, *_ in table), any(sells(q, data) for _, q, *_ in table)
    top = f"⏰ <b>{day} 아침에 {'사고팔' if sell else '살'} 종목이 있습니다</b>"
    if first:
        top += f"\n처음 사는 날입니다. {'목록마다 ' if len(table) > 1 else ''}1~5위를 같은 금액씩 삽니다."
    parts = [top]
    for title, q, *_ in table:
        now = sells(q, data)
        rows = [f"<b>매도</b> {name(c)}" for c in now]
        rows += [f"<b>매수</b> {name(c)}" + (f", 종가 {price:,}원" if (price := info.get(c, (c, 0))[1]) else "") for c in q["in"]]
        rows = rows or ["사고팔 종목 없음"]
        rows += [f"거래정지 {name(c)}: 다시 거래되는 날 아침에 매도" for c in q["out"] if c not in now]
        parts.append("\n".join([f"<b>{title}</b>", *rows]))
    parts += [f"<b>{title}</b>\n순위 계산이 늦어져 이번에는 빠졌습니다. 사이트에서 확인해 주세요." for title, p in (("추세 후보찾기", picks), ("세력찾기", flow)) if not p]
    if both := n.twice(picks, flow, name):
        parts.append("\n".join(both))
    how = ("한 시간 늦은 오전 10시에 장이 열립니다. 10시 전에" if at.hour == 10 else "오전 8시 30분부터 9시 전까지") + " KRX 시장가로 주문하면 시가에 체결됩니다."
    if sell:
        how += " 먼저 팔고, 체결되면 그 돈으로 같은 목록의 새 종목을 바로 삽니다."
        if any(len(q["in"]) > 1 for _, q, *_ in table):
            how += " 살 종목이 여럿이면 같은 금액씩 나눕니다."
    links = ", ".join(f'<a href="{SITE}#{k}">{title}</a>' for p, k, title in ((picks, "picks", "추세 후보찾기"), (flow, "flow", "세력찾기")) if p)
    parts.append(f"{how}\n사이트에서 자세히 보기: {links}")
    if TEST:
        parts.insert(0, f"👀 미리 보기입니다. {day} 오전 {at.hour - LEAD // 60}시에 아래처럼 보내 드립니다.")
    return "\n\n".join(parts)


# ── 실행 ──

def plan():
    now = dt.datetime.now(KST)
    step, found = "none", due(now)
    if found:
        left = (found[0] - now).total_seconds() / 60 - LEAD
        step = "later" if left > REACH and not TEST else "send"
        print(f"아침 알림 {found[0]:%m-%d %H:%M} 개장: 보낼 때까지 {max(left, 0):,.0f}분, {step}")
    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"next={step}\nnow={int(now.timestamp())}\n")


def send():
    found = due(dt.datetime.now(KST))
    if not found:
        return
    while not TEST and (left := (found[0] - dt.datetime.now(KST)).total_seconds() - LEAD * 60) > 0:
        time.sleep(min(left, 900))
    try:
        found = due(dt.datetime.now(KST))  # 기다리는 동안 순위가 바뀌었으면 새 것으로 보낸다
        if not found:
            return
    except (OSError, ValueError) as e:
        print(f"::warning::사이트를 다시 읽지 못해 기다리기 전에 읽은 순위로 보냅니다: {type(e).__name__}")
    token = re.search(r"\d{6,}:[\w-]{30,}", os.environ.get("TELEGRAM_TOKEN", ""), re.ASCII)
    chat = token and n.reveal(token.group(), n.read(n.STATE).get("to"))
    if not chat:
        return print("::warning::텔레그램이 연결되어 있지 않아 보내지 않습니다")
    at, picks, flow, data = found
    try:
        text = message(at, picks, flow, data)
    except Exception as e:  # 세력찾기 표에 뜻밖의 값이 있어도 추세 후보찾기는 보낸다
        if not (picks and flow):
            raise
        print(f"::warning::세력찾기를 빼고 보냅니다: {type(e).__name__} {e}")
        flow, text = None, message(at, picks, None, data)
    n.call(token.group(), "sendMessage", chat_id=chat, text=text, parse_mode="HTML", link_preview_options={"is_disabled": True})
    if not TEST:
        with open(STATE, "w", encoding="utf-8") as f:
            json.dump({"sent": str(at.date())}, f)
    print(f"아침 알림 {at:%m-%d %H:%M} 개장: {'미리 보기를 ' if TEST else ''}보냈습니다 ({', '.join(t for t, p in (('추세 후보찾기', picks), ('세력찾기', flow)) if p)})")


if __name__ == "__main__":
    try:
        {"plan": plan, "send": send}[sys.argv[1]]()
    except RuntimeError as e:
        sys.exit(f"::error::아침 알림을 보내지 못했습니다: {e}")
