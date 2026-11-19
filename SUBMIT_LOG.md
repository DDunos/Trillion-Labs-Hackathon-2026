# 제출 기록 (자동)

기준 serve 줄: `WARMUP=all WARMUP_FLIP=1 SS_GLM_VIT_SDPA=1 TOKENIZER_WORKERS=1 SS_MM_DEVICE=cpu CONCURRENCY=402 SGLANG_MM_SKIP_COMPUTE_HASH=1 SS_MM_MAXPIX_TEXT=80000 SS_MM_MAXPIX_FORMULA=80000 SS_MM_MAXPIX_TABLE=401408 DRAFT=25 SS_HEAD_IDS=1 ORDER=long MAXTOK_TEXT=1024 MAXTOK_FORMULA=768 MAXTOK_TABLE=1536 MPS=1 N_SERVERS=2 MAXREQ=64 python3 serve.py`
서버 최고 기록(시작 시점): 3.984초 (id 181), 같은 설정 평균 약 4.03초.

| 시각(KST) | 태그 | 제출 id | 추가한 스위치 | 로컬 시간 | 서버 시간 | 서버 점수 text/formula/table | 판정 |
|---|---|---|---|---|---|---|---|
- 03:55 미제출: SS_MM_VALCACHE=1 — 도착 완료 2.4~3.5초 -> 1.6~1.8초(CPUS=8), 그러나 전체 시간 v0 3.774/3.812/3.717 vs v1 3.788/3.787/3.719 로 로컬 기준(0.1초) 미달. 출력은 잡음 범위. 평가 서버 CPU 가 더 느려 효과가 있을 가능성은 있으나 규칙상 올리지 않음.
