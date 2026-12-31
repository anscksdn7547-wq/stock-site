# 시장을 이긴 주식

코스피·코스닥 전 종목을 원하는 조건으로 검색하고, 지수보다 더 올랐는지 덜 올랐는지 추이를 보는 사이트입니다.

화면: 종목 목록(조건 검색), 업종 지도, 종목 비교, 오늘의 변화, 후보 찾기

## 실행

Python 3.9 이상만 있으면 됩니다. 추가 설치는 없습니다.

```bash
python3 server.py
```

브라우저에서 http://localhost:8000 을 엽니다. 켜져 있는 동안 10분마다 시세를 새로 받습니다.

## 인터넷에 배포 (GitHub Pages)

저장소의 Settings → Pages → Source를 "GitHub Actions"로 바꾸면 `.github/workflows/deploy.yml`이
평일 장중 약 20분 간격으로 시세를 갱신해 배포합니다. 예약 실행은 GitHub 사정에 따라 늦어질 수 있습니다.

### 장 마감 시세

`.github/workflows/close.yml`이 장 마감 시세가 사이트에 반영됐는지 확인하고, 안 됐으면 배포를 다시 시킵니다.
원본 자료가 늦으면 `update_data.py`가 한국거래소(data.krx.co.kr)에서 종가를 직접 받습니다.

## 구성

- `update_data.py` 시세 수집·정리 → `site/data.json`
- `picks.py` 코스피200·코스닥150 안에서 후보 찾기와 매달 성적 기록 → `site/picks.json`. 뽑은 후보는 `records` 브랜치의 `record.json`에 매 거래일 커밋으로 남습니다.
- `research/index350.py` 후보 규칙의 과거 비교(2000년부터, 상장폐지 종목 포함) → `research/index350.json`, 이어 붙일 과거 가격과 편입 명단 → `research/seed.json`
- `research/backtest.py` 위험 신호의 과거 성적 → `research/history.json`
- `server.py` 사이트 실행 + 자동 갱신
- `site/index.html` 화면 전체

## 데이터 기준

- 출처: [FinanceData/fdr_krx_data_cache](https://github.com/FinanceData/fdr_krx_data_cache) (KRX 시세). 실시간이 아니며 갱신이 늦어질 수 있습니다.
- 전 종목 시세는 2026-03-06부터 있고, 날이 지나면 최대 약 1년(260거래일)까지 쌓입니다.
- 지수 대비(%p) = 종목 등락률 − 지수 등락률.
- 과거 주가는 액면분할·증자 등 기준가 변경을 반영해 환산합니다. 현금배당은 반영하지 않습니다.
- 출처에는 장중에 수집된 채 확정되지 않은 날이 있습니다. 이런 날의 종가는 다음 거래일 기준가로 복원하고, 평균 거래량·거래대금 계산에서는 제외합니다.
- PER·PBR 같은 재무 지표는 출처에 없어 포함하지 않았습니다.
- 코스피200·코스닥150 편입 명단은 공개 자료가 없어 선정 방식(6개월 평균 시가총액, 거래대금 하위 15% 제외)대로 재현한 것입니다. 실제 명단과 몇 종목 다를 수 있습니다.
