#!/usr/bin/env python3
"""사이트 실행: python3 server.py  →  http://localhost:8000

켜져 있는 동안 10분마다 새 시세를 받아옵니다.
"""
import functools
import gzip
import http.server
import os
import sys
import threading
import time

import update_data

SITE = os.path.join(update_data.HERE, "site")
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8000


def refresh_forever():
    while True:
        try:
            d = update_data.build()
            print(f"[시세 갱신] {d['updated']} / 기준일 {d['dates'][-1]}", flush=True)
        except Exception as e:  # 네트워크 오류가 나도 기존 데이터로 계속 동작
            print(f"[갱신 실패, 10분 뒤 재시도] {e}", flush=True)
        time.sleep(600)


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_GET(self):
        if self.path.split("?")[0] == "/data.json" and "gzip" in self.headers.get("Accept-Encoding", ""):
            try:
                with open(update_data.OUT, "rb") as f:
                    body = gzip.compress(f.read(), 5)
            except FileNotFoundError:
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            super().do_GET()

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    if not os.path.exists(update_data.OUT):
        print("처음 실행: 시세를 받는 중입니다. 잠시만 기다려 주세요.", flush=True)
        update_data.build()
    threading.Thread(target=refresh_forever, daemon=True).start()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), functools.partial(Handler, directory=SITE))
    print(f"열기: http://localhost:{PORT}  (종료: Ctrl+C)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
