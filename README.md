# Escape Velocity (팀 RCO)

Trillion Labs Agent AI Hackathon 2026, Track 2 "Gravity OCR Speed Run" 제출 코드입니다.

GravityOCR 추론 시간을 평가 서버(L40S, test 402크롭) 기준 **10.95초에서 4.67초로 57% 줄였습니다.** 품질은 97.21에서 97.09이고, 통과선까지 과제마다 0.65점 이상 남아 있습니다. 모델 가중치와 디코딩 알고리즘은 바꾸지 않았습니다.

## 결과

| 제출 | 변경 | test 시간 | text / formula / table |
|---|---|---|---|
| 13, 14 | 베이스라인 (레퍼런스 그대로) | 10.965 / 10.935초 | 97.24 / 95.88 / 98.5 |
| 17 | 워밍업을 dev 전체로 확대 | 10.505초 | 동일 |
| 20 | L40S용 ViT CUDA 그래프 | 7.278초 | 통과 |
| 28 | 실행 한도 96, 402건 동시 전송, 요청별 해시 생략 | 6.591초 | 통과 |
| 47 | 과제별 픽셀 상한, 전처리를 CPU로 | 5.038초 | 96.89 / 95.94 / 98.37 |
| 93 | 서버 2대 + NVIDIA MPS | 4.674초 | 96.89 / 95.94 / 98.38 |
| 100 | 위와 같고 서버당 전처리 워커 1개 | 4.688초 | 96.91 / 95.94 / 98.37 |

통과선은 text 96.24 / formula 94.88 / table 97.5입니다. 시간은 3회 중앙값, 점수는 3회 중 최저값입니다.

## 최종 설정

`team.yaml` 한 줄입니다 (제출 100).

```yaml
serve: WARMUP=all WARMUP_FLIP=1 SS_GLM_VIT_SDPA=1 TOKENIZER_WORKERS=1 SS_MM_DEVICE=cpu CONCURRENCY=402 SGLANG_MM_SKIP_COMPUTE_HASH=1 SS_MM_MAXPIX_TEXT=80000 SS_MM_MAXPIX_FORMULA=200000 SS_MM_MAXPIX_TABLE=401408 MPS=1 N_SERVERS=2 MAXREQ=64 python3 serve.py
```

평가 하네스는 정해진 환경 변수만 넘겨주므로 설정은 전부 `serve:` 명령 앞에 붙였습니다.

| 옵션 | 하는 일 | 구현 위치 |
|---|---|---|
| `WARMUP=all` | 워밍업을 dev 전체로 한다. 레퍼런스의 워밍업 96크롭에는 텍스트가 하나도 없었다 | `serve.py` |
| `WARMUP_FLIP=1` | 워밍업 이미지를 180도 돌려 보낸다. 로컬에서 dev가 캐시에 맞아 시간이 낙관적으로 나오는 편향을 없앤다 | `serve.py` |
| `SS_GLM_VIT_SDPA=1` | ViT 어텐션 백엔드를 PyTorch SDPA로 감싸 FA3 없이 CUDA 그래프를 캡처한다 | `glm_vit_graph_runner.py` |
| `CONCURRENCY=402`, `MAXREQ` | 402건을 한꺼번에 보내고 서버의 동시 실행 한도를 올린다 | `serve.py`, `serve.sh` 인자 |
| `SGLANG_MM_SKIP_COMPUTE_HASH=1` | 요청마다 픽셀 전체에 하던 SHA-256 해시를 생략한다 (SGLang 기존 스위치) | SGLang |
| `SS_MM_DEVICE=cpu` | 이미지 전처리를 GPU가 아니라 CPU에서 한다. 전처리가 GPU를 두고 모델과 다투지 않는다 | `processors/glm4v.py` |
| `SS_MM_MAXPIX_TEXT/FORMULA/TABLE` | 과제별 입력 이미지 픽셀 상한. 넘는 이미지만 28의 배수 크기로 줄인다 | `processors/glm4v.py` |
| `MPS=1` | NVIDIA MPS 데몬을 띄운다. 여러 프로세스의 커널이 GPU에서 동시에 실행된다 | `serve.py` |
| `N_SERVERS=2` | 같은 GPU에 SGLang 서버 2대를 띄우고 요청을 번갈아 보낸다. 재시도는 다음 서버로 간다 | `serve.py` |
| `TOKENIZER_WORKERS=1` | 서버당 전처리 워커 1개. 8코어 장비에서 워커가 여럿이면 기동이 300초를 넘길 수 있다 | `serve.sh` 인자 |

## 바꾼 파일

| 파일 | 내용 |
|---|---|
| `team.yaml` | 실행 명령 |
| `serve.py` | 레퍼런스 기반. 워밍업, 재시도, 다중 서버, MPS, 실행 뒤 통계 출력 |
| `gravityocr/sglang/python/sglang/srt/multimodal/glm_vit_graph_runner.py` | SDPA 래퍼로 L40S에서 ViT 그래프 캡처. 계측 스위치 |
| `gravityocr/sglang/python/sglang/srt/multimodal/processors/glm4v.py` | CPU 전처리, 과제별 픽셀 상한, 전처리 시간 통계 |
| `gravityocr/sglang/python/sglang/srt/speculative/selfspec_fast_attn.py` | 측정 전용 스위치 하나. 제출 설정에서는 원본과 같게 동작 |

`gravityocr/` 아래 파일은 trida-stack의 `inference/gravityocr/`를 덮어쓰는 파일만 담았습니다. 고정된 툴체인(CUDA, PyTorch, Triton, FlashInfer, SGLang 0.5.10)은 그대로입니다.

## 핵심 변경 세 가지

### 1. L40S에서 꺼져 있던 ViT 가속

스택의 ViT CUDA 그래프는 FA3 어텐션 백엔드에서만 캡처되는데, FA3는 H100 전용입니다. L40S에서는 로그에 `[ss-vit-graph] OFF: ViT attention backend is VisionTritonAttention, graphs need fa3`가 찍히고 느린 경로로 돌았습니다. 측정 구간 12초 중 7.3초가 ViT였습니다.

크롭 한 장의 ViT는 마스크 없는 전체 어텐션이므로, 각 블록의 어텐션 백엔드를 SDPA 한 번으로 감싸면 저자들의 그래프 캡처 코드를 그대로 쓸 수 있습니다. 그래프 512개가 전부 캡처되고 자가 검사를 통과합니다. 기동이 32초 늘고 메모리를 0.44GB 더 씁니다. 커널이 달라 출력이 비트 단위로 같지는 않아서 품질은 평가 서버 제출로 확인했습니다.

### 2. 모델 앞단의 낭비

- 스케줄러가 요청마다 픽셀 전체를 해시했습니다. 크롭이 전부 달라 캐시 적중이 없으므로 생략했습니다.
- 전처리가 별도 프로세스에서 GPU를 쓰고 있었습니다. CPU로 옮겼습니다.
- 디코드 비용은 이미지 토큰 수에 비례합니다. 과제별 픽셀 상한으로 품질 여유를 시간으로 바꿨습니다.

상한별 test 점수는 아래와 같습니다. dev에서는 표를 줄여도 점수가 유지됐지만 test에서는 12만 픽셀에서 탈락했습니다. 이후 품질 판정은 서버 제출로만 했습니다.

| 과제 | 상한(픽셀)별 test 점수 | 통과선 |
|---|---|---|
| text | 8만 96.89, 6.5만 96.35, 5만 95.03(탈락) | 96.24 |
| formula | 20만 95.94, 8만 95.67, 5만 95.52 | 94.88 |
| table | 40만 98.37, 20만 97.67, 17만 97.55, 12만 95.70(탈락) | 97.5 |

### 3. 서버 2대와 MPS

5초 근처에서 측정한 결과입니다.

- 요청 402건은 1.16초에 전부 스케줄러에 도착합니다. 앞단은 병목이 아닙니다.
- 스케줄러는 파이썬 한 스레드로 GPU에 작은 일을 순서대로 넣습니다. ViT는 호출마다 약 2.3ms의 고정비가 있고, 그 사이 GPU 연산기는 대부분 비어 있습니다.

서버를 2대로 늘리면 오히려 느려졌습니다(4.75초 → 5.10초). 프로세스가 다르면 GPU가 번갈아 가며 실행하기 때문입니다. MPS를 켜면 두 프로세스의 커널이 동시에 실행되고, 같은 구성이 4.31초가 됩니다. 평가 서버에서는 5.04초가 4.67초가 됐습니다. MPS 사용은 멘토에게 허용 여부를 확인했습니다.

## 재현

스타터 킷의 안내대로 `track2-base:v1` 이미지와 dev 세트를 준비한 뒤 실행합니다.

```bash
cd ~/starting_kit
python3 local_run.py --team ../my-team --dev-set ../dev-set
```

로그의 `[reference] [stats]` 줄에 과제별 지연, 토큰 수, 재시도 수가 나옵니다. `MPS: daemon started`가 보이면 MPS가 켜진 것입니다.

## 측정용 스위치

제출 설정에는 넣지 않습니다.

| 스위치 | 용도 |
|---|---|
| `SS_SCHED_PROF=1` | 스케줄러 단계별 누적 시간과 요청 도착 곡선(`[ss-prof]`, `[ss-arr]`) |
| `SS_SCHED_PROF=2` | 위와 같고 배치마다 GPU를 동기화해 GPU 시간을 단계에 귀속 |
| `SS_GLM_VIT_TIME=1` | ViT 호출 시간 |
| `CPUS=8` | 프로세스가 쓰는 CPU 코어 수를 제한해 평가 서버(8 vCPU)를 흉내 |
| `SS_ABL_NOSEED=1` | 드래프트의 두 번째 어텐션 패스를 생략. 출력이 달라지므로 시간 측정에만 사용 |

## 시도했지만 채택하지 않은 것

코드에는 남아 있고 기본값이 꺼져 있습니다.

| 시도 | 결과 |
|---|---|
| 프리필 배치의 이미지를 ViT 한 번에 묶기 (`SS_VIT_BATCH`) | 자가 검사 통과. 9장 묶음 29.5ms, 한 장씩 34.8ms. 전체 시간 차이 없음 |
| 새 요청을 모아서 프리필 (`SS_PREFILL_MIN`) | 시간 차이 없음 |
| 전처리 스레드 풀 (`SS_MM_THREADS`) | 요청 실패 발생 |
| 이미지 전체를 같은 비율로 축소 (`SS_MM_SCALE`) | 상한 방식보다 나쁨 |
| MPS 없는 다중 서버 | 5.10초로 악화 |
| 서버 3대, 4대 | 3대는 2대와 같고 4대는 기동 실패 |
| 드래프트 길이 축소, 디코드 그래프 범위 확대, 전송 순서 변경 | 차이 없거나 느려짐 |

## 규칙 준수

- 네트워크를 쓰지 않습니다.
- zip, `$TRACK2_DIR`, `$TRACK2_DEV_DIR` 밖의 파일을 읽지 않습니다.
- 실행 사이에 출력을 저장하거나 재사용하지 않습니다. 워밍업은 dev 크롭만 씁니다.
- test 크롭을 식별해 다르게 답하지 않습니다. 과제 종류는 manifest에 주어진 값만 씁니다.
- 고정된 툴체인과 엔진을 바꾸지 않습니다.
