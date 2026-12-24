# 작업 요청: AnBoIms의 신분증 OCR을 GravityOCR(해커톤 최적화판)로 교체 검토 및 이식

너는 20년차 시니어 AI 엔지니어로서 이 작업을 맡는다. 아래 배경을 읽고, **먼저 측정과 설계안을 보고한 뒤** 내가 승인하면 구현한다.

## 1. 저장소 (모두 공개, 먼저 전부 클론해서 읽어라)

| 저장소 | 역할 |
|---|---|
| https://github.com/AnBoIms/Temustargram | **대상의 운영(배포) 코드.** 실제로 고칠 곳은 여기다. `docker-compose.yml`로 backend(Flask, 5000), mmdetection(5001), craft(5002), srnet(5003), frontend(React, 3000)를 띄운다 |
| https://github.com/AnBoIms/AnBoIms | 대상의 연구·실험 저장소(모델 학습, 합성 데이터 생성기 `TIDC/`, 실험 코드). `DDunos/AnBoIms`는 이 저장소의 사본이고 마지막 커밋(b36617e)까지 같다 |
| https://github.com/trillion-labs/trida-stack (커밋 `79ed00c72c99ad71edd301302a75bc15ada8e927`) | **서빙 스택은 여기서 구한다.** 해커톤 평가 이미지가 쓰던 바로 그 커밋이다. `inference/gravityocr/`에 SGLang 0.5.10용 패치, 설치 스크립트(`sglang/setup.sh`), 서빙 스크립트(`serve.sh`)가 있다 |
| https://github.com/trillion-labs/GravityOCR | GravityOCR 논문 쪽 저장소(MIT). 설명과 문서 참고용. 여기 `patches/sglang/`은 trida-stack의 파일과 다르니 섞지 마라 |
| https://github.com/DDunos/Trillion-Labs-Hackathon-2026 | 내가 해커톤에서 고친 GravityOCR 오버레이와 클라이언트(`serve.py`). **읽기만 한다** |

조직 `AnBoIms`의 나머지 저장소(`.github`, `SRNet_logs`)는 이번 작업과 관계없다. 아래 설명과 코드가 다르면 코드가 맞다.

## 2. AnBoIms의 현재 OCR 구조 (내가 확인한 것)

- 운영 백엔드는 `Temustargram/backend/app.py`(Flask)다. `/upload`에서 mmdetection 서비스(파인튜닝한 Mask R-CNN)로 신분증·간판을 찾고, 간판이면 craft 서비스로 텍스트 영역을 찾는다. `/load_result`에서 선택한 객체를 처리하고, 간판 글자 교체는 srnet 서비스에 맡긴다. 모델마다 컨테이너 하나, HTTP로 부르는 구조다.
- **신분증 OCR은 backend 컨테이너 안에서 돈다.** `Temustargram/backend/idcard_processor.py`가 `easyocr.Reader(['ko','en'])`를 만들고 `ocr_result(path)`가 `reader.readtext(path)`를 그대로 돌려준다. 결과는 줄마다 `(4점 좌표, 텍스트, 신뢰도)`다. backend 이미지는 `python:3.9`, `easyocr==1.7.0`.
- 흐름: 원근 보정으로 펴진 신분증 크롭 → `ocr_result()` → `process_ocr_results()`가 이름·주민등록번호·주소를 분류 → `process_bounding_box()`가 그 **박스 위치**에 가명 텍스트 이미지를 덮어쓴다. 셋 중 하나라도 못 찾으면 `apply_blur()`로 블러 처리한다.
- 분류는 좌표에 의존한다: "주민등록증" 글자 하단 y 아래에서 가장 가까운 줄 = 이름, `^[0-9\-]+$` = 주민등록번호, 그 아래 = 주소.
- **간판**은 craft로 텍스트를 **탐지**하고 SRNet으로 글자를 바꿔 쓴다. 글자 **인식**은 쓰지 않는 것으로 보인다. 확인해라.
- 모델 가중치는 저장소에 없고 README의 구글 드라이브 링크에서 받는다. 받을 수 없으면 신분증 OCR 비교는 크롭 이미지만으로도 할 수 있으니 막히지 말고 진행해라.

## 3. 가져올 GravityOCR에 대해 알아야 할 것

**모델 선택: 한국어 모델을 써라.** 공식 저장소의 기본 가중치 `trillionlabs/GravityOCR`의 모델 카드는 언어를 영어·중국어로만 적는다. Hugging Face에는 한국어판 `trillionlabs/GravityOCR-KO`(1B)가 따로 있고, 해커톤도 한국어 데이터였다. 신분증은 한국어이므로 **`GravityOCR-KO`를 기본으로 쓴다.** 모델 카드 기준 라이선스는 MIT, 언어는 한국어와 영어이고, `block_diffusion.json`이 들어 있어 self-speculative 디코딩이 된다. 해커톤에서 쓴 리비전은 `6c749d417879037da8a1f6af4cf9aaa7632308bc`다. 0단계에서 영어·중국어판도 참고로 같이 재라.

**스택: trida-stack의 고정 커밋에서 구한다.** `inference/gravityocr/sglang/setup.sh`가 SGLang 0.5.10에 패치를 적용해 가상 환경을 만들고, `inference/gravityocr/serve.sh`가 OpenAI 호환 서버를 띄운다. 프롬프트는 과제별로 `Text Recognition:` / `Table Recognition:` / `Formula Recognition:`이고 요청 하나에 영역 하나다. `serve.sh`는 H100(Hopper)만 통과시키는 사전 검사가 있어서 다른 GPU에서는 `SKIP_PREFLIGHT=1`이 필요하다.

**해커톤 오버레이는 이 커밋 위에 그대로 덮인다.** 2026-12-24에 확인했다: 해커톤 저장소의 `gravityocr/sglang/python/` 7개 파일이 이 스택 위에 깨끗하게 적용되고 문법 검사를 통과한다(GPU 실행은 확인하지 않았다). 정확한 변경분은 해커톤 저장소의 `patches/overlay_vs_trida-stack_79ed00c.patch`에 있다. 스위치는 전부 기본 꺼짐이므로, 먼저 스택을 그대로 띄워 기준을 잡은 뒤 오버레이를 덮고 아래 "가져온다" 항목만 켜라. 켤 때마다 같은 입력에서 텍스트가 같은지 확인해라. `serve.py`(대회 하네스용 클라이언트)는 가져올 필요 없다.

해커톤 최적화는 **"402장을 한꺼번에 빨리"** 처리하는 데 맞춰져 있다. AnBoIms는 사진 한 장에서 신분증 한두 개를 처리하는 대화형 서비스라 성격이 다르다.

| 해커톤 변경 | AnBoIms에서 | 이유 |
|---|---|---|
| ViT 어텐션을 SDPA로 감싸 CUDA 그래프 사용 (`SS_GLM_VIT_SDPA=1`) | **가져온다 (H100이 아닐 때)** | 공식 ViT 그래프는 FA3(H100 전용)에서만 켜진다. L4·L40S 같은 Ada GPU에서 꺼지는 가속을 되살린다. H100에서는 필요 없다 |
| 출력층이 argmax만 반환 (`SS_HEAD_IDS=1`) | **가져온다** | 출력 동일, 디코드 비용 감소 |
| 전처리 검증 클래스 재사용 (`SS_MM_VALCACHE=1`) | **가져온다** | 출력 동일, 이미지당 전처리 시간 감소. 공식 스택의 transformers 버전에서도 같은 낭비가 있는지 먼저 확인 |
| 요청별 해시 생략 (`SGLANG_MM_SKIP_COMPUTE_HASH=1`) | 가져온다 | SGLang 기존 스위치. 출력 동일 |
| 전처리를 CPU로 (`SS_MM_DEVICE=cpu`) | 측정 후 결정 | 동시 요청이 적으면 이득이 작을 수 있음 |
| 과제별 픽셀 상한 (`SS_MM_MAXPIX_*`) | **기본은 끈다** | 속도를 위해 정확도를 깎은 설정. 신분증 작은 글자에 불리할 수 있음 |
| 과제별 출력 길이 상한 (`MAXTOK_*`) | 넉넉하게 | 신분증은 짧아 문제는 적지만 자르지 않게 |
| 서버 2대 + NVIDIA MPS, `LANES`, `DRAFT_LIST`, `ORDER`, `CONCURRENCY=402`, `WARMUP=all` | **가져오지 않는다** | 대량 배치용 |
| 측정 전용 스위치 (`CPUS`, `SS_ROUNDLOG`, `SS_SCHED_PROF` 등) | 넣지 않는다 | 측정용 |

해커톤 기록(402장 10.95초 → 3.68초)은 **처리량**이다. GravityOCR이 EasyOCR보다 **신분증에서 더 정확하다는 근거는 아직 없다.** 해커톤 데이터는 문서 크롭(텍스트·수식·표)이었다. 그래서 0단계에서 직접 비교해야 한다.

## 3-1. GPU: Colab CLI로 직접 잡아서 쓴다

GPU 작업은 Google Colab CLI(PyPI `google-colab-cli`, 명령 `colab`)로 원격 런타임을 잡아서 한다. **설치와 로그인(`colab auth`)은 내가 직접 하니, 로그인이 필요하면 멈추고 알려라.** 명령과 옵션은 `colab help`, `colab <명령> --help`로 확인하고 추측하지 마라. 알려진 명령: `colab new -s 이름 --gpu <종류>`(런타임 할당), `colab ssh -s 이름`(셸, `--proxy-mode`로 OpenSSH ProxyCommand), `colab exec`, `colab run`(일회성), `colab sessions`(목록).

GPU는 네가 골라라. 기준은 이렇다.
- 모델은 1B라 메모리는 거의 문제가 되지 않는다. 판단 기준은 **아키텍처와 bf16 지원, 드라이버의 CUDA 버전(12.8 이상), 비용**이다.
- 내 판단: **L4가 1순위**다. L40S와 같은 Ada 아키텍처라 해커톤에서 고친 ViT 가속이 그대로 의미가 있고, 24GB면 충분하고 싸다. **T4는 피하라**(Turing, bf16 미지원, FlashInfer·SGLang 지원이 불확실). 공식 결과와 대조할 때만 H100을 잠깐 써라.
- 고르기 전에 이 계정에서 쓸 수 있는 종류를 CLI로 확인하고, 런타임을 띄운 직후 `nvidia-smi`로 GPU와 드라이버 CUDA 버전을 확인해라.
- **유료 GPU는 놀고 있어도 컴퓨트 단위를 쓴다.** 작업이 끝나면 바로 런타임을 내리고, 세션 이름과 사용 시간을 보고에 적어라.
- Colab 런타임에서는 Docker를 쓰지 못한다고 가정하고, trida-stack의 `sglang/setup.sh`로 `uv` 가상 환경에 설치해라. 런타임은 언제든 끊길 수 있으니 설치 명령과 결과물(측정 CSV, 스크립트)은 로컬 저장소 쪽에 남겨라.

## 4. 핵심 설계 문제: 좌표

AnBoIms는 이름·주민번호·주소의 **위치**에 가명 텍스트를 덮어써야 하는데, GravityOCR은 위치를 주지 않는다. 그래서 EasyOCR을 통째로 바꿀 수 없다. 후보는 이렇다. 장단점을 비교해 추천해라.

- **A. 탐지는 그대로, 인식만 GravityOCR:** EasyOCR(또는 CRAFT)의 탐지 박스로 줄을 자르고, 각 줄 크롭을 GravityOCR 텍스트 인식에 보낸다. 좌표는 기존 것, 글자는 GravityOCR. 줄 여러 개를 한 번에 보내 배치로 처리할 수 있다.
- **B. 원근 보정 후 고정 영역:** 신분증은 이미 정해진 형식으로 펴진다. 이름·주민번호·주소 칸의 위치를 형식 기준 상대 좌표로 정하고, 그 칸만 잘라 GravityOCR에 보낸다. 탐지가 필요 없지만 신분증 종류(주민등록증, 운전면허증 등)마다 틀이 필요하다.
- **C. 통째로 인식 후 문자열 매칭:** 신분증 크롭 전체를 GravityOCR로 읽어 텍스트를 얻고, EasyOCR 박스와 문자열로 맞춰 위치를 찾는다. 복잡하고 오류가 많아 보이지만 검토는 해라.

## 5. 진행 순서

**0단계: 측정 (구현 전에 반드시)**
1. 공식 스택을 Colab GPU에 띄우고, 해커톤 변경을 옮기기 전의 기준 지연 시간을 잰다.
2. 신분증 크롭 샘플로 EasyOCR, GravityOCR-KO(스택 그대로), GravityOCR-KO(해커톤 변경 적용), 참고로 GravityOCR(영어·중국어판)을 비교해라. 지표: 필드별 정확도(이름, 주민번호, 주소의 문자 단위 정확도와 완전 일치율), 분류 성공률(블러로 빠지는 비율), 신분증 한 장당 지연 시간, GPU 메모리, 모델 로드 시간.
3. 평가용 이미지는 **실제 개인 신분증을 쓰지 말고** 견본·합성 이미지를 써라. `AnBoIms/AnBoIms`의 `TIDC/`(신분증 합성 생성기로 보임, `datasets/` 포함)와 `Image_Inpainting/create_text_image.py`를 확인해 쓸 수 있으면 써라. 정답 텍스트가 있는 세트를 50장 이상 만들어라. 이미지는 Colab 런타임과 로컬에만 두고 커밋하지 마라.
4. 결과를 표로 보고하고 A/B/C 중 추천안을 근거와 함께 제시한 뒤 **멈춰라.** 내가 승인하면 1단계로 간다.

**1단계: 이식 (승인 후)**
- `Temustargram/backend/idcard_processor.py`의 `ocr_result()`와 같은 반환 형식 `[(4점 좌표, 텍스트, 신뢰도), ...]`을 유지하는 어댑터로 만들어 `process_ocr_results()` 이하를 건드리지 않게 해라. 신뢰도가 없으면 그 사실을 문서에 적고 기본값 규칙을 정해라.
- 백엔드 설정 하나(환경 변수 `OCR_BACKEND=easyocr|gravity`)로 둘을 바꿀 수 있게 하고, 기본값은 지금처럼 EasyOCR로 둬라. GravityOCR 서버가 안 떠 있으면 EasyOCR로 자동 복귀해라.
- GravityOCR은 다른 모델처럼 **별도 서비스**로 둔다. `docker-compose.yml`에 `gravityocr` 서비스(예: 포트 5004, GPU 할당)를 추가하고 backend가 HTTP(OpenAI 호환)로 부르게 해라. backend 이미지(`python:3.9`)에는 SGLang을 넣지 않는다. 서비스용 Dockerfile 또는 설치 문서를 만들어라.
- 가져온 해커톤 변경은 어디서 왔는지(해커톤 저장소의 파일과 커밋)를 주석과 README에 남겨라.

**2단계: 검증**
- 0단계와 같은 세트로 다시 재서 표로 보고해라. 블러로 빠지는 비율이 늘거나 필드 정확도가 떨어지면 채택하지 않는다.

## 6. 규칙

- 수정은 `AnBoIms/Temustargram`에 한다. 기본 브랜치에 직접 push하지 말고 `feat/gravityocr` 브랜치에서 작업한다. push 권한이 없으면 내 계정(DDunos)으로 포크해서 올리고 PR 링크를 줘라.
- 가중치, Docker 이미지, 신분증 이미지, 개인정보가 담긴 파일은 커밋하지 마라.
- 해커톤 저장소와 trida-stack, GravityOCR 저장소는 읽기만 한다.
- GPU 작업은 3-1절대로 Colab CLI로 한다. Colab 로그인, 결제, 구글 드라이브 접근처럼 내 계정이 필요한 일은 멈추고 요청해라.
- 측정하지 않은 성능 주장(예: "GravityOCR이 더 정확하다")을 쓰지 마라.

## 7. 첫 응답으로 원하는 것

1. 저장소들을 읽고 파악한 구조 요약 (위 2, 3절과 다른 점이 있으면 지적)
2. GravityOCR 재현 계획: 어느 가중치(KO 여부), 어느 GPU를 왜 골랐는지, 막히는 것
3. 0단계 측정 계획 (데이터, 지표, 명령)
4. 질문이 있으면 그것까지. 그다음 0단계를 시작해라.
