# GravityOCR 추론 엔진 최적화 보고 (박스 1, 11-20 02:22 ~ 06:30 KST)

## 0. 현재 최고 설정

- **서버 기록: 3.715초 (제출 id 242, 통과: text 96.88 / formula 95.67 / table 97.66).** 시작 시점 최고는 3.984초(id 181)였다.
- **zip: `~/eng/best_auto.zip`** (= `~/eng/sub/s2_L6.zip`). 오버레이만 따로: `~/eng_overlay.zip` (`gravityocr/` + `serve.py`).
- **serve 줄 전체:**

```
SS_MM_VALCACHE=1 LANES=table,formula/text DRAFT_LIST=25,9 WARMUP=all WARMUP_FLIP=1 SS_GLM_VIT_SDPA=1 TOKENIZER_WORKERS=1 SS_MM_DEVICE=cpu CONCURRENCY=402 SGLANG_MM_SKIP_COMPUTE_HASH=1 SS_MM_MAXPIX_TEXT=80000 SS_MM_MAXPIX_FORMULA=80000 SS_MM_MAXPIX_TABLE=401408 DRAFT=25 SS_HEAD_IDS=1 ORDER=long MAXTOK_TEXT=1024 MAXTOK_FORMULA=768 MAXTOK_TABLE=1536 MPS=1 N_SERVERS=2 MAXREQ=64 python3 serve.py
```

서버 제출 이력(전체는 `~/eng/SUBMIT_LOG.md`):

| id | 추가한 스위치 | 서버 시간 | text / formula / table | 판정 |
|---|---|---|---|---|
| 212 | 없음 (기존 최고 설정을 `~/eng` 트리로 반복) | 3.971 | 96.90 / 95.67 / 97.67 | 통과. 스위치를 끈 eng 트리가 기존과 같게 돈다는 확인 |
| 217 | `SS_MM_VALCACHE=1` | 3.882 | 96.88 / 95.67 / 97.66 | 통과, 채택 (사람이 올린 반복 3.871 / 3.866과 일치) |
| 243 | + `LANES=table,formula/text DRAFT_LIST=25,13` | 3.795 | 96.88 / 95.78 / 97.67 | 통과 |
| **242** | + `LANES=table,formula/text DRAFT_LIST=25,9` | **3.715** | 96.88 / 95.67 / 97.66 | **통과, 현재 최고** |
| 247 | + `LANES=table,formula/text DRAFT_LIST=25,7` | 3.789 | 96.85 / 95.67 / 97.67 | 통과, 25,9보다 느림 |

## 1. 채택 권고

### 1.1 `SS_MM_VALCACHE=1` (전처리의 검증용 클래스 재사용)

- **하는 일:** transformers의 `ProcessorMixin._merge_kwargs`가 프로세서 호출마다 `validate_typed_dict`를 부르고, 그 안에서 매번 `make_dataclass`(내부 `exec`)로 검증용 dataclass를 새로 만든다. 필드 구성이 같으면 처음 만든 클래스를 다시 쓰게 했다. 검증 자체는 매번 그대로 수행하고 모델 입력은 바뀌지 않는다.
- **효과:** 전처리 한 건 8.08ms → 5.36ms(CPU 벤치). 서버당 도착 완료 2.4~3.5초 → 1.6~1.8초(CPUS=8).
- **시간:** 서버 3.957~4.002초 → 3.866~3.882초(약 0.1초). **이 박스에서는 차이가 없다**(CPUS=8: 기준 3.774 / 3.812 / 3.717, 적용 3.788 / 3.787 / 3.719). 이 박스는 GPU가 한계라 도착이 빨라져도 전체가 줄지 않는데, 평가 서버는 CPU가 느려 전처리가 실제로 발목을 잡고 있었다.
- **출력:** 기준 대비 9~15개 크롭 차이(기준끼리 10~13개), 점수 동일. HF 프로세서 출력 텐서는 `torch.equal`로 같다.
- **READY:** 서버 기동 86~90초 + 워밍업 8~10초 = 약 97초. 변화 없음.

### 1.2 `LANES=table,formula/text DRAFT_LIST=25,9` (과제별 드래프트 길이)

- **하는 일:** 서버 0은 표와 수식을 K=25로, 서버 1은 텍스트를 K=9로 돈다. `DRAFT_LIST`는 이번에 추가한 스위치로 서버별 `DRAFT`를 준다. `LANES`는 원래 있던 스위치다.
- **왜 듣는가:**
  - 텍스트는 K=25에서 라운드당 평균 10개만 커밋해 행의 60%를 버린다. K=9로 줄이면 같은 토큰을 훨씬 적은 GPU 작업으로 낸다. 이 박스는 GPU가 한계라 그대로 시간이 된다.
  - 전체 시간을 정하던 요청은 라운드당 4개만 커밋하는 긴 본문 크롭(약 70라운드 필요)이다. 텍스트 전용 서버에서는 이 크롭이 1.1초에 들어가고(섞였을 때는 1.8~2.5초), 라운드가 가볍다.
  - 예전 lanes 실험이 졌던 이유인 쏠림이 이 배정에서는 없다. 두 서버 완료 시각이 3.46~3.49초 / 3.36~3.38초로 맞는다.
- **시간(이 박스, CPUS=8):**

| 설정 | 시간(초) | 완료 시각 서버0 / 서버1 |
|---|---|---|
| 기준 (VALCACHE만), 라운드 로그 포함 | 3.777 / 3.737 / 3.772 | 번갈아 배정 |
| 기준 (VALCACHE만), 스위치 없이 | 3.788 / 3.787 / 3.719 | |
| `25,13`, 라운드 로그 포함 | 3.508 / 3.582 | 3.49 / 3.37, 3.56 / 3.41 |
| `25,13`, 스위치 없이 | 3.533 / 3.541 / 3.531 | |
| **`25,9`**, 라운드 로그 포함 | 3.479 / 3.512 | 3.46 / 3.36, 3.49 / 3.38 |
| **`25,9`**, 스위치 없이 (재측정) | L6C_PLACEHOLDER | |
| `25,7` | 3.449 / 3.464 | 3.43 / 3.35 |
| `25,5` | 3.519 / 3.513 | 3.49 / 3.49, 3.44 / 3.50 |
| `29,7` | 3.469 / 3.434 | 3.44 / 3.45, 3.41 / 3.39 |
| `29,9` | A29B_PLACEHOLDER | |
| `23,7` | 3.471 / 3.558 | 3.45 / 3.37, 3.54 / 3.29 |
| `21,9` | 3.520 / 3.504 | 3.50 / 3.29 |

  기준 대비 0.25~0.3초 빠르다(채택선 0.15초 통과, 모든 실행에서). 서버에서는 0.15초(3.87 → 3.715).
- **출력:** 기준 대비 10~15개 크롭 차이(기준끼리 13개). 점수 text 96.90~96.94 / formula 95.32~95.39 / table 98.19~98.23으로 기준 범위 안.
- **READY:** 기동 86~90초 + 워밍업 8~10초. 변화 없음.
- **CPUS 제한 없는 측정은 하지 못했다**(시간 부족). 위 표는 전부 CPUS=8이다.
- **주의할 점:**
  - 서버에서는 `25,7`(3.789)이 `25,9`(3.715)보다 느렸다. 로컬에서는 7이 0.04초 빨랐으므로 로컬 0.05초 미만 차이는 서버 순위를 예측하지 못한다.
  - 배정의 균형은 과제 구성에 달려 있다. dev는 표 63 / 텍스트 210 / 수식 129다. 테스트셋의 구성이 크게 다르면 한 서버가 먼저 끝나 손해를 본다. 서버 결과가 좋았으므로 테스트셋 구성도 비슷한 것으로 보인다.
  - 테스트셋의 2,700토큰짜리 표는 K=25에서 약 110라운드가 필요하다. 표 서버의 완료 시각은 이 표가 정할 가능성이 높다. 표·수식 쪽 K=29는 로컬에서 25와 같았다(`29,9`는 위 표 참고).

## 2. 바꾼 파일

`git log --oneline` (이번 작업분):

```
GITLOG_PLACEHOLDER
```

| 파일 | 변경 |
|---|---|
| `gravityocr/.../multimodal/processors/glm4v.py` | **`SS_MM_VALCACHE=1`**: `huggingface_hub.dataclasses._build_strict_cls_from_typed_dict`를 필드 구성별 캐시로 감싼다. 기본 꺼짐. |
| `serve.py` | **`DRAFT_LIST`**: 서버별 `DRAFT`(`LANES`와 같이 써서 과제별 K). `ORDER2=px\|bytes`: 과제 안에서 큰 크롭부터(효과 없음, 꺼 둠). `SS_CLIENT_PRESCALE=N`: 상한 넘는 크롭을 클라이언트에서 N개 프로세스로 미리 축소(서버와 픽셀 동일, 전체 시간 이득 없음, 꺼 둠). `CPUSLOW`: 측정 전용. |
| `gravityocr/.../managers/mm_utils.py` (원본 복사 후 수정) | `SS_PF_ASYNC=1`: 프리필 안의 호스트-GPU 동기화 지점 제거(픽셀을 page-locked 버퍼로 옮겨 비동기 복사, 이미지 토큰 수를 호스트에서 계산, 임베딩 scatter를 nonzero 없이). 값은 같다. 이득이 없어 꺼 둠. |
| `gravityocr/.../multimodal/glm_vit_graph_runner.py` | `SS_PF_ASYNC=1`일 때 ViT rotary cos/sin을 (h, w)별로 GPU에 캐시. |
| `gravityocr/.../speculative/selfspec_diffusion_worker.py` | `SS_ROUNDLOG=1`(측정 전용): 라운드마다 시각, 배치, 요청별 커밋 수를 한 줄 출력. |

- 모든 스위치는 기본 꺼짐이다. 꺼진 상태의 eng 트리는 서버에서 3.971초(id 212)로 기존 설정과 같게 돌았다.
- `mm_utils.py`의 원본(`~/base-src`)이 이미지 안에서 실제로 빌드되는 파일과 같은지 `cmp`로 확인했다.
- 도구: `quick_eng.py`, `q.sh` / `qc.sh`(실행), `score_quick.py`(GPU 없이 채점), `pcmp.py`(출력 비교), `prof/rl_report.py` · `prof/arep.py` · `prof/tracks.py`(라운드 로그 분석), `prof/spy2.py` · `prof/fe_report.py`(py-spy 요약), `prof/fe_bench*.py` · `prof/check_prescale.py`(CPU 검증), `sub.sh`(제출).

