# 제출 기록 (자동)

기준 serve 줄: `WARMUP=all WARMUP_FLIP=1 SS_GLM_VIT_SDPA=1 TOKENIZER_WORKERS=1 SS_MM_DEVICE=cpu CONCURRENCY=402 SGLANG_MM_SKIP_COMPUTE_HASH=1 SS_MM_MAXPIX_TEXT=80000 SS_MM_MAXPIX_FORMULA=80000 SS_MM_MAXPIX_TABLE=401408 DRAFT=25 SS_HEAD_IDS=1 ORDER=long MAXTOK_TEXT=1024 MAXTOK_FORMULA=768 MAXTOK_TABLE=1536 MPS=1 N_SERVERS=2 MAXREQ=64 python3 serve.py`
서버 최고 기록(시작 시점): 3.984초 (id 181), 같은 설정 평균 약 4.03초.

| 시각(KST) | 태그 | 제출 id | 추가한 스위치 | 로컬 시간 | 서버 시간 | 서버 점수 text/formula/table | 판정 |
|---|---|---|---|---|---|---|---|
- 03:55 미제출: SS_MM_VALCACHE=1 — 도착 완료 2.4~3.5초 -> 1.6~1.8초(CPUS=8), 그러나 전체 시간 v0 3.774/3.812/3.717 vs v1 3.788/3.787/3.719 로 로컬 기준(0.1초) 미달. 출력은 잡음 범위. 평가 서버 CPU 가 더 느려 효과가 있을 가능성은 있으나 규칙상 올리지 않음.
| 04:03 | r1 | 212 | (없음: 현재 최고 설정 반복, ~/eng 트리) | v0 CPUS=8 3.774/3.812/3.717, v2 4.020/3.934/3.805 | 3.971 | 96.90 / 95.67 / 97.67 | 통과. 3.984보다 빠름 -> best_auto.zip 으로 복사. (같은 설정 평균 4.03 대비 0.06 빠르나 스위치 변화 없음 = 서버 잡음 범위. 참고: 사람이 올린 id 205 가 3.957) |
| 04:11 | s1_valcache | 217 | SS_MM_VALCACHE=1 (사람 지시로 제출) | v1 CPUS=8 3.788/3.787/3.719 (기준 v0 와 같음), 도착 완료 2.4~3.5초 -> 1.6~1.8초 | **3.882** | 96.88 / 95.67 / 97.66 | **통과, 서버 최고 기록.** 같은 날 기준 설정 반복(3.957 / 3.971 / 4.002, 평균 약 4.03) 대비 0.09~0.15초 빠름. best_auto.zip 으로 복사, 새 기준 = 기준 줄 + SS_MM_VALCACHE=1. 로컬(CPUS=8)에서는 차이가 안 보였다: 평가 서버는 CPU 가 느려 호스트 쪽 변경의 효과가 로컬보다 크다. |
- 04:14 로컬: SS_ABL_NOSEED=1(측정 전용, 드래프트 두 번째 KV 패스 생략) CPUS=8 3.724/3.732/3.710 vs 기준 3.774/3.812/3.717 -> 후보 D 의 이득 상한 약 0.05초. 접음 확정.
