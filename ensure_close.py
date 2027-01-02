#!/usr/bin/env python3
"""장 마감 시세와 그날의 세 후보찾기가 사이트에 반영될 때까지 책임지는 감시 작업 (GitHub Actions에서 실행).

GitHub의 예약 실행은 자주 늦거나 건너뛴다. 그래서 하루에 여러 번 예약해 두고, 그중 하나라도
실행되면 마감까지 기다렸다가 배포를 시키고, 실제 사이트에서 확인될 때까지 다시 시도한다.
"""
import datetime as dt
import json
import os
import subprocess
import sys
import time
import urllib.request

import update_data as u

SITE, REPO = sys.argv[1], sys.argv[2]
LIMIT = time.monotonic() + 5.4 * 3600  # 작업 하나의 최대 실행 시간은 6시간


def log(msg):
    print(f"{dt.datetime.now(u.KST):%m-%d %H:%M} {msg}", flush=True)


def settled():
    """어느 날 마감까지 반영됐는지. 후보가 마지막 거래일 종가로 계산되지 않았으면 덜 된 것으로 본다"""
    try:
        with urllib.request.urlopen(f"{SITE}version.json?t={time.time()}", timeout=20) as r:
            v = json.load(r)
        for key, name in (("picks", "추세 후보찾기"), ("flow", "세력찾기"), ("low", "저점돌파 찾기")):
            if not v["provisional"] and (v.get(key) or "") < v["last"]:
                log(f"{v['last']} {name}가 아직 계산되지 않았습니다 (마지막 계산: {v.get(key)})")
                return ""
        return v.get("settled") or ""
    except (OSError, ValueError, KeyError) as e:
        log(f"사이트 확인 실패: {e}")
        return ""


def main():
    now = dt.datetime.now(u.KST)
    ready = dt.datetime.combine(now.date(), u.KRX_READY, u.KST) + dt.timedelta(minutes=2)
    if now.weekday() < 5 and dt.time(11) <= now.time() < ready.time():
        log(f"장 마감을 기다립니다 ({ready:%H:%M}까지)")
        time.sleep((ready - now).total_seconds())
    target = u.last_close_weekday(dt.datetime.now(u.KST))
    wait = 10
    force = os.environ.get("FORCE") == "1"  # 시험용: 이미 반영됐어도 배포를 한 번 시킨다
    while force or settled() < target:
        force = False
        if time.monotonic() > LIMIT - 60 * (wait + 5):
            sys.exit(f"{target} 마감 시세를 반영하지 못했습니다.")
        log(f"{target} 마감 시세나 후보가 아직 없어 배포를 실행합니다")
        subprocess.run(["gh", "workflow", "run", "deploy.yml", "-R", REPO, "--ref", "main"], check=False)
        for _ in range(10):
            time.sleep(30)
            if settled() >= target:
                break
        else:
            log(f"아직 반영되지 않아 {wait}분 뒤 다시 시도합니다")
            time.sleep(wait * 60)
            wait = min(wait * 2, 40)
    log(f"확인 완료: {target}까지 마감 시세가 반영되어 있습니다")


main()
