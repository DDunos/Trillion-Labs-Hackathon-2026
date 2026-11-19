"""Track 2 reference team: plain GravityOCR, as trida-stack serves it. Its test score is the baseline.

Starts trida-stack's inference/gravityocr/serve.sh (patched SGLang, self-speculative decoding, FAST=1) on loopback,
warms it up on a few dev crops, signals READY, then answers each job by sending every crop concurrently to
/v1/chat/completions with the task prompt, temperature 0 and max_tokens 4096 (trida-stack's documented request).

Teams start from this file. Settings (environment): MODE (self-spec | causal), CONCURRENCY, MAXREQ, TOKENIZER_WORKERS.
"""
import base64
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

WORK = os.environ["TRACK2_DIR"]
DEV = os.environ.get("TRACK2_DEV_DIR", "")
PORT = 30000
# N_SERVERS>1: 같은 GPU 에 SGLang 서버를 여러 개 띄우고 요청을 나눠 보낸다. 서버 하나의 스케줄러는 파이썬 한 스레드라
# 호스트 쪽 처리에 묶여 GPU 를 다 쓰지 못한다. 서버를 늘리면 그 호스트 작업이 여러 코어에서 병렬로 돈다.
#   SRV_MEMFRAC : 서버별 --mem-fraction-static (기본: 1개면 serve.sh 기본값, 여러 개면 0.85)
#   SRV_TOKENS  : 서버별 KV 풀 크기 --max-total-tokens (여러 개일 때만, 기본 120000). 두 서버가 메모리를 나눠 쓰게 고정한다.
N_SERVERS = int(os.environ.get("N_SERVERS", "1"))
PORTS = [PORT + i for i in range(N_SERVERS)]
URLS = [f"http://127.0.0.1:{p}" for p in PORTS]
URL = URLS[0]
CONCURRENCY = int(os.environ.get("CONCURRENCY", "48"))   # self-spec's default --max-running-requests
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "4096"))
# 과제별 출력 길이 상한 (없으면 MAX_TOKENS). 모델이 같은 말을 반복하며 상한까지 가는 "폭주" 출력 하나가 있으면 그 요청이
# 마지막까지 남아 전체 시간을 정한다. 정상 출력의 최대 길이보다 넉넉히 크게 잡아 폭주만 일찍 끊는다.
TASK_MAXTOK = {t: int(os.environ[k]) for t, k in (("text", "MAXTOK_TEXT"), ("formula", "MAXTOK_FORMULA"), ("table", "MAXTOK_TABLE"))
               if os.environ.get(k)}
# --- instrumented variant (x00): 기본값은 레퍼런스와 동일하게 동작한다 ---
ORDER = os.environ.get("ORDER", "manifest")     # manifest | task (table, formula, text 순) | size (파일 큰 순)
RETRIES = int(os.environ.get("RETRIES", "2"))   # 실패한 크롭 재시도 횟수 (빈 답은 0점이라 표 1개 실패 = -1.6점)
TASK_RANK = {"table": 0, "formula": 1, "text": 2}
ORDER2 = os.environ.get("ORDER2", "")           # "" | px | bytes : 같은 과제 안에서 큰 크롭부터 (run_manifest 참고)
WARMUP = os.environ.get("WARMUP", str(2 * CONCURRENCY))   # 워밍업 크롭 수, 또는 "all" (dev 전체)
WARMUP_PASSES = int(os.environ.get("WARMUP_PASSES", "1"))
WARMUP_FLIP = os.environ.get("WARMUP_FLIP", "0") == "1"   # 워밍업 이미지를 180도 돌려 보낸다 (캐시 편향 제거)
# 돌린 이미지는 글자로 읽히지 않아 모델이 max_tokens 까지 같은 말을 반복하는 일이 있다. 워밍업에서만 상한을 낮춘다.
WARMUP_MAXTOK = int(os.environ.get("WARMUP_MAXTOK", "1536"))
# SRV_WINDOW>0 (N_SERVERS>1 일 때만): 서버마다 동시에 보내 둔 요청 수를 이 값으로 제한하고, 나머지는 공용 대기열에서
# 자리가 난 서버가 가져간다. 번갈아 배정(기본)은 서버별 일감이 조금씩 달라 한쪽이 먼저 끝나고 논다. 이 방식은
# 빨리 비는 서버가 더 많이 가져가서 두 서버가 거의 같은 시점에 끝난다. 값은 MAXREQ 보다 넉넉히 크게 잡는다
# (서버가 전처리해 둔 대기 요청이 항상 남아 있도록).
SRV_WINDOW = int(os.environ.get("SRV_WINDOW", "0"))
# LANES: 과제별 전용 서버. "table/text,formula" 이면 표는 서버 0, 텍스트와 수식은 서버 1 로 보낸다 (슬래시로 서버 구분.
#   세미콜론은 team.yaml 의 serve 명령을 셸이 실행할 때 명령 구분자로 읽혀서 쓸 수 없다).
#   배경: 한 요청의 지연은 (라운드 수) x (라운드 한 번의 시간)이고, 라운드 시간은 같이 도는 요청 수에 비례한다. 출력이 수천
#   토큰인 표가 짧은 요청 수십 개와 한 배치에 묶여 있으면 그 표가 전체 시간을 정한다. 표만 모으면 다른 표가 끝날수록 배치가
#   작아져서 긴 표의 라운드가 빨라진다. 적히지 않은 과제는 번갈아 배정한다.
#   MAXREQ_LIST="32,96", TW_LIST="1,2": 서버별 실행 한도와 전처리 워커 수 (없으면 MAXREQ, TOKENIZER_WORKERS).
#   한 과제를 여러 서버에 적으면("table/text,formula/text,formula") 그 서버들에 번갈아 보낸다.
#   SRV_TOKENS_LIST="90000,40000,40000": 서버별 KV 풀 크기 (없으면 SRV_TOKENS).
LANES = {}
for _i, _grp in enumerate(g for g in os.environ.get("LANES", "").replace(";", "/").split("/") if g.strip()):
    for _t in _grp.split(","):
        LANES.setdefault(_t.strip(), []).append(_i % N_SERVERS)


def _per_server(name, idx):
    vals = [v.strip() for v in os.environ.get(name, "").split(",") if v.strip()]
    return vals[idx] if idx < len(vals) else None


def log(msg):
    print(f"[reference] {msg}", flush=True)


HERE = os.path.dirname(os.path.abspath(__file__))   # your folder (the unzipped submission)
SGLANG = os.environ.get("SGLANG_SRC", "/opt/sglang")
TRIDA_GOCR = os.path.join(os.environ.get("TRIDA_STACK", "/opt/trida-stack"), "inference", "gravityocr")


def own(name, stock):
    """Your copy of `name` in your folder if there is one, else the base image's (README, "Change the inference code
    and weights"): weights/ (model folder), gravityocr/ (your copy of trida-stack's inference/gravityocr/)."""
    mine = os.path.join(HERE, name)
    return mine if os.path.exists(mine) else stock


def build_sglang():
    """SGLang as trida-stack's sglang/setup.sh builds it, from YOUR gravityocr/sglang/ where you have a file and the
    image's otherwise: SGLang 0.5.10 (from the image's git history; no network) + gravityocr_selfspec.patch + the
    python/ files (the image's, then yours on top). Untimed (load phase), a few seconds. Returns the folder to put
    first on PYTHONPATH."""
    stock = os.path.join(TRIDA_GOCR, "sglang")
    base = open(own("gravityocr/sglang/BASE_COMMIT.txt", os.path.join(stock, "BASE_COMMIT.txt"))).read().split()[0]
    patch = own("gravityocr/sglang/gravityocr_selfspec.patch", os.path.join(stock, "gravityocr_selfspec.patch"))
    out = os.path.join(os.environ["HOME"], "sglang-build")
    subprocess.run(["rm", "-rf", out], check=True)
    os.makedirs(out)
    subprocess.run(f"git --git-dir={SGLANG}/.git archive {base} python/sglang | tar x -C {out}", shell=True, check=True)
    subprocess.run(["git", "apply", "--include=python/sglang/*", patch], cwd=out, check=True)
    version = os.path.join(SGLANG, "python", "sglang", "_version.py")   # written at install, not in git
    if os.path.exists(version):
        subprocess.run(["cp", version, os.path.join(out, "python", "sglang")], check=True)
    for files in (os.path.join(stock, "python"), own("gravityocr/sglang/python", None)):
        if files and os.path.isdir(files):
            subprocess.run(["cp", "-r", files + "/.", os.path.join(out, "python")], check=True)
    log(f"built SGLang: base {base[:7]} + patch {patch} + python/ files (image's, then {HERE}/gravityocr/sglang/python)")
    return os.path.join(out, "python")


def start_server(idx=0, prebuilt=None):
    env = dict(os.environ)
    env.update({
        "VBIN": os.path.join(SGLANG, ".venv-sglang", "bin"),
        "CKPT": own("weights", os.environ.get("GRAVITYOCR_WEIGHTS", "/opt/gravityocr/weights")),
        "MODE": os.environ.get("MODE", "self-spec"),
        "FAST": "1",
        "PORT": str(PORTS[idx]),
        "SKIP_PREFLIGHT": "1",        # serve.sh only accepts Hopper (9.0); the L40S is 8.9
        "HF_HOME": os.path.join(os.environ["HOME"], ".cache", "huggingface"),
    })
    # One tokenizer worker (serve.sh's default since trida-stack v0.2.0): with two, the server dropped connections
    # on the L40S under load (68 dev crops lost). Kept explicit so an older serve.sh behaves the same.
    env["TOKENIZER_WORKERS"] = _per_server("TW_LIST", idx) or os.environ.get("TOKENIZER_WORKERS", "1")
    if PRESCALE > 0:    # 클라이언트가 이미 줄였다: 서버는 다시 줄이지 않는다 (같은 규칙을 두 번 적용하지 않게)
        for k in ("SS_MM_MAXPIX", "SS_MM_MAXPIX_TEXT", "SS_MM_MAXPIX_FORMULA", "SS_MM_MAXPIX_TABLE"):
            env[k] = "0"
        for k in ("SS_MM_SCALE", "SS_MM_SCALE_TEXT", "SS_MM_SCALE_FORMULA", "SS_MM_SCALE_TABLE"):
            env[k] = "1"
    if _per_server("DRAFT_LIST", idx):      # DRAFT_LIST="25,13": 서버별 드래프트 길이 (LANES 와 같이 써서 과제별 K 를 준다)
        env["DRAFT"] = _per_server("DRAFT_LIST", idx)
    if _per_server("MAXREQ_LIST", idx) or os.environ.get("MAXREQ"):
        env["MAXREQ"] = _per_server("MAXREQ_LIST", idx) or os.environ["MAXREQ"]
    # Your gravityocr/ (trida-stack's inference/gravityocr/, edited; a full copy or only the files you changed): its
    # serve.sh runs, and with a gravityocr/sglang/ SGLang is rebuilt from it (any file you lack comes from the image)
    # and the server and every process it starts import that build before the image's.
    if N_SERVERS > 1:
        env["MEMFRAC"] = os.environ.get("SRV_MEMFRAC", "0.85")
        env["EXTRA_ARGS"] = (os.environ.get("EXTRA_ARGS", "") + " --max-total-tokens "
                             + (_per_server("SRV_TOKENS_LIST", idx) or os.environ.get("SRV_TOKENS", "120000"))).strip()
    elif os.environ.get("SRV_MEMFRAC"):
        env["MEMFRAC"] = os.environ["SRV_MEMFRAC"]
    sglang = "base image"
    if own("gravityocr/sglang", None):
        sglang = prebuilt or build_sglang()
        env["PYTHONPATH"] = sglang + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    script = own("gravityocr/serve.sh", os.path.join(TRIDA_GOCR, "serve.sh"))
    log(f"starting[{idx}] {script} MODE={env['MODE']} FAST=1 PORT={env['PORT']} CKPT={env['CKPT']} sglang={sglang} "
        f"MEMFRAC={env.get('MEMFRAC', 'default')} EXTRA_ARGS={env.get('EXTRA_ARGS', '')!r} "
        f"MAXREQ={env.get('MAXREQ', 'default')} TW={env['TOKENIZER_WORKERS']} lanes={LANES or '-'}")
    return subprocess.Popen(["bash", script], env=env, start_new_session=True)


def start_servers():
    prebuilt = build_sglang() if own("gravityocr/sglang", None) else None     # SGLang 조립은 한 번만
    return [start_server(i, prebuilt) for i in range(N_SERVERS)]


def wait_ready(servers, timeout=840):
    deadline = time.monotonic() + timeout
    pending = set(range(len(servers)))
    while time.monotonic() < deadline:
        for i in sorted(pending):
            if servers[i].poll() is not None:
                sys.exit(f"[reference] server {i} exited with code {servers[i].returncode}")
            try:
                with urllib.request.urlopen(f"{URLS[i]}/v1/models", timeout=5) as r:
                    if r.status == 200:
                        pending.discard(i)
                        log(f"server {i} ready")
            except Exception:
                pass
        if not pending:
            return
        time.sleep(1)
    sys.exit("[reference] server not ready in time")


def _flipped_png(image_path):
    """워밍업 전용: 같은 크기의 다른 그림(180도 회전)을 만든다. 패치 격자와 시퀀스 길이는 실제 크롭과 같아서
    커널, 그래프, 메모리 풀은 똑같이 데워지지만, 내용이 달라 서버의 접두부 캐시에는 본 크롭이 남지 않는다.
    로컬에서는 dev 가 test 역할을 겸하므로, 이게 없으면 워밍업한 크롭이 측정 구간에서 캐시에 맞아 시간이 낙관적으로 나온다."""
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.open(image_path).transpose(Image.ROTATE_180).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


# ---- SS_CLIENT_PRESCALE=N (기본 0 = 끔): 과제별 픽셀 상한을 넘는 크롭을 보내기 전에 N 개 프로세스로 미리 줄인다 -----------
# 서버의 전처리 워커는 서버당 1개라 큰 PNG 의 디코드와 리사이즈가 한 줄로 처리된다(서버당 초당 약 100건). 같은 일을 여기서
# 병렬로 해 두면 서버 워커는 이미 줄어든 작은 PNG 만 디코드한다. 줄이는 코드는 서버 쪽 processors/glm4v.py 의
# _ss_task / _ss_downscale 과 한 글자도 다르지 않아야 한다(같은 Pillow, 같은 반올림, 같은 BICUBIC, RGB 변환 뒤 리사이즈).
# 결과는 무손실 PNG 로 보내므로 서버가 얻는 픽셀 배열이 서버가 직접 줄였을 때와 같다. 켜면 서버 쪽 상한은 끈다
# (start_server: 두 번 줄이면 28 배수 반올림 때문에 크기가 달라질 수 있다). 모든 크롭에 같은 규칙을 적용한다
# (상한 이하인 크롭은 서버에서도 그대로 통과하므로 원본 바이트를 그대로 보낸다). 실행 사이에 저장하는 것은 없다.
PRESCALE = int(os.environ.get("SS_CLIENT_PRESCALE", "0") or 0)
_PS_POOL = None


def _ps_f(name, default):
    v = os.environ.get(name, "")
    return float(v) if v else default


_PS_SCALE = _ps_f("SS_MM_SCALE", 1.0)
_PS_SCALE_BY_TASK = {"text": _ps_f("SS_MM_SCALE_TEXT", _PS_SCALE), "table": _ps_f("SS_MM_SCALE_TABLE", _PS_SCALE),
                     "formula": _ps_f("SS_MM_SCALE_FORMULA", _PS_SCALE)}
_PS_SCALE_MINPIX = int(os.environ.get("SS_MM_SCALE_MINPIX", "0") or 0)
_PS_MAXPIX = int(os.environ.get("SS_MM_MAXPIX", "0") or 0)
_PS_MAXPIX_BY_TASK = {t: int(os.environ.get(f"SS_MM_MAXPIX_{t.upper()}", "") or _PS_MAXPIX) for t in ("text", "table", "formula")}


def _ps_task(input_text):      # == processors/glm4v.py _ss_task
    if isinstance(input_text, str):
        if "Table Recognition" in input_text:
            return "table"
        if "Formula Recognition" in input_text:
            return "formula"
    return "text"


def _ps_target(w, h, scale, maxpix):
    """processors/glm4v.py _ss_downscale 의 크기 계산과 같다. 줄일 필요가 없으면 None."""
    s = scale if (scale < 1.0 and w * h > _PS_SCALE_MINPIX) else 1.0
    if maxpix > 0 and w * h * s * s > maxpix:
        s = (maxpix / float(w * h)) ** 0.5
    if s >= 1.0:
        return None
    nw = max(28, int(round(w * s / 28.0)) * 28)
    nh = max(28, int(round(h * s / 28.0)) * 28)
    if nw >= w and nh >= h:
        return None
    return nw, nh


def _ps_work(args):
    """풀 프로세스에서 실행: 요청에 실을 이미지 바이트를 만든다."""
    import io
    from PIL import Image
    image_path, prompt, flip = args
    im = Image.open(image_path)           # 헤더만 읽는다(크기). 픽셀 디코드는 실제로 줄일 때만
    tk = _ps_task(prompt)
    w, h = im.size
    tgt = _ps_target(w, h, _PS_SCALE_BY_TASK[tk], _PS_MAXPIX_BY_TASK[tk])
    if tgt is None and not flip:
        im.close()
        return open(image_path, "rb").read()
    if flip:                               # 워밍업 전용 (_flipped_png 과 같은 그림)
        im = im.transpose(Image.ROTATE_180)
    if tgt is not None:
        if im.mode != "RGB":               # 서버는 RGB 로 바꾼 뒤에 줄인다 (base_processor._load_single_item)
            im = im.convert("RGB")
        im = im.resize(tgt, Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def ocr(image_path, prompt, flip=False, url=None, max_tokens=None):
    if _PS_POOL is not None:
        raw = _PS_POOL.apply(_ps_work, ((image_path, prompt, flip),))
    else:
        raw = _flipped_png(image_path) if flip else open(image_path, "rb").read()
    b64 = base64.b64encode(raw).decode()
    mt = max_tokens or MAX_TOKENS
    body = {"model": "glm-ocr", "temperature": 0.0, "max_tokens": min(WARMUP_MAXTOK, mt) if flip else mt,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": prompt}]}]}
    req = urllib.request.Request(f"{url or URL}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.loads(r.read())
    return out["choices"][0]["message"]["content"] or "", (out.get("usage") or {}).get("completion_tokens", 0)


def run_manifest(folder, limit=None, stats=None, flip=False):
    t_start = time.monotonic()
    items = [json.loads(l) for l in open(os.path.join(folder, "manifest.jsonl")) if l.strip()][:limit]
    if ORDER == "task":      # 긴 출력(표)부터 보내 꼬리 시간을 줄인다. sort 는 안정 정렬이라 과제 안 순서는 유지
        items.sort(key=lambda m: TASK_RANK.get(m.get("task"), 3))
    elif ORDER == "long":    # 출력이 긴 과제부터: 표(평균 450토큰) -> 텍스트(230) -> 수식(70). 마지막에 들어가는 요청이
        # 짧을수록 대기열이 빈 뒤의 마무리 구간(작은 배치로 도는 라운드 수)이 짧다.
        items.sort(key=lambda m: {"table": 0, "text": 1, "formula": 2}.get(m.get("task"), 3))
    elif ORDER == "size":
        items.sort(key=lambda m: -os.path.getsize(os.path.join(folder, m["image"])))
    if ORDER2 in ("px", "bytes"):
        # ORDER2 (기본 꺼짐): ORDER 가 정한 과제 순서는 그대로 두고, 같은 과제 안에서는 큰 크롭부터 보낸다 (px = 가로x세로,
        # bytes = 파일 크기). 전체 시간은 라운드를 가장 많이 도는 요청(가장 긴 표, 긴 본문)이 끝나는 시각으로 정해지는데,
        # manifest 순서로는 그런 요청이 과제의 맨 뒤에 올 수 있다(가장 큰 표가 표 63개 중 63번째). 늦게 들어간 긴 요청은
        # 다른 요청이 다 끝난 뒤 혼자 남아 꼬리를 만든다. 모든 크롭에 같은 규칙(크기순)을 적용하며 내용은 보지 않는다.
        def _sz(m):
            path = os.path.join(folder, m["image"])
            if ORDER2 == "bytes":
                return os.path.getsize(path)
            try:
                with open(path, "rb") as f:
                    head = f.read(24)
                if head[:8] == b"\x89PNG\r\n\x1a\n":
                    return int.from_bytes(head[16:20], "big") * int.from_bytes(head[20:24], "big")
                from PIL import Image
                with Image.open(path) as im:
                    return im.size[0] * im.size[1]
            except Exception:
                return os.path.getsize(path)
        rank, groups = {}, []
        for m in items:                       # 과제 묶음이 처음 나온 순서를 유지한다
            t = m.get("task")
            if t not in rank:
                rank[t] = len(groups)
                groups.append([])
            groups[rank[t]].append(m)
        if ORDER == "manifest":               # 과제 순서가 없으면 전체를 크기순으로
            groups = [items]
        items = [m for g in groups for m in sorted(g, key=lambda m: -_sz(m))]
    rows = []
    lane_n = {}
    for k, m in enumerate(items):          # 서버 배정: 보내는 순서대로 번갈아 (과제가 서버마다 고르게 섞인다)
        lane = LANES.get(m.get("task"))    # LANES 가 있으면 과제별 전용 서버(들)
        if lane:
            j = lane_n.get(m.get("task"), 0)
            lane_n[m.get("task")] = j + 1
            m["_srv"] = lane[j % len(lane)]
        else:
            m["_srv"] = k % N_SERVERS

    def one(m):
        t0 = time.monotonic()
        text, toks, tries = "", 0, 0
        for tries in range(1, RETRIES + 2):
            try:   # 재시도는 다음 서버로 보낸다
                text, toks = ocr(os.path.join(folder, m["image"]), m["prompt"], flip,
                                 URLS[(m["_srv"] + tries - 1) % N_SERVERS], TASK_MAXTOK.get(m.get("task")))
                break
            except Exception as e:  # one bad crop must not sink the job
                log(f"crop {m['id']} failed (try {tries}): {e}")
        t1 = time.monotonic()
        rows.append((m["id"], m.get("task", "?"), t0 - t_start, t1 - t_start, toks, tries, len(text), m["_srv"]))
        return m["id"], text

    if SRV_WINDOW > 0 and N_SERVERS > 1:
        import queue
        import threading
        todo = queue.SimpleQueue()
        for k, m in enumerate(items):
            todo.put((k, m))
        results = [None] * len(items)

        def worker(srv):
            while True:
                try:
                    k, m = todo.get_nowait()
                except queue.Empty:
                    return
                m["_srv"] = srv
                results[k] = one(m)

        threads = [threading.Thread(target=worker, args=(i % N_SERVERS,), daemon=True) for i in range(SRV_WINDOW * N_SERVERS)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    else:
        with ThreadPoolExecutor(CONCURRENCY) as pool:
            results = list(pool.map(one, items))
    if stats is not None:
        stats["rows"], stats["total"] = rows, time.monotonic() - t_start
    return results


def report(name, stats):
    """DONE 을 만든 뒤에 호출한다 (시계 밖). team_process_*.log 에 한눈에 볼 요약을 남긴다."""
    rows, total = stats["rows"], stats["total"]
    if not rows:
        return
    ends = sorted(r[3] for r in rows)
    pct = lambda p: ends[min(len(ends) - 1, int(len(ends) * p))]
    toks = sum(r[4] for r in rows)
    log(f"[stats] {name}: n={len(rows)} total={total:.2f}s order={ORDER} conc={CONCURRENCY} "
        f"servers={N_SERVERS} tokens={toks} tok/s={toks / total:.0f} retried={sum(1 for r in rows if r[5] > 1)} "
        f"empty={sum(1 for r in rows if r[6] == 0)} maxtok={MAX_TOKENS}/{TASK_MAXTOK or '-'}")
    log(f"[stats] 완료 시점: 50%={pct(0.5):.2f}s 90%={pct(0.9):.2f}s 95%={pct(0.95):.2f}s 99%={pct(0.99):.2f}s "
        f"100%={ends[-1]:.2f}s  (90%~100% 구간이 길면 꼬리가 병목)")
    for task in ("text", "formula", "table"):
        tr = [r for r in rows if r[1] == task]
        if not tr:
            continue
        lat = sorted(r[3] - r[2] for r in tr)
        tk = [r[4] for r in tr]
        log(f"[stats] {task:8s} n={len(tr):3d} 지연 평균={sum(lat) / len(lat):.2f}s 중앙={lat[len(lat) // 2]:.2f}s "
            f"최대={lat[-1]:.2f}s | 토큰 합={sum(tk)} 평균={sum(tk) / len(tk):.0f} 최대={max(tk)} "
            f"| 마지막 완료={max(r[3] for r in tr):.2f}s")
    if N_SERVERS > 1:
        for i in range(N_SERVERS):
            sr = [r for r in rows if r[7] == i]
            if sr:
                log(f"[stats] server {i}: n={len(sr)} 토큰 합={sum(r[4] for r in sr)} 마지막 완료={max(r[3] for r in sr):.2f}s "
                    f"(window={SRV_WINDOW})")
    for r in sorted(rows, key=lambda r: -r[3])[:8]:
        log(f"[stats] 늦게 끝난 크롭: {r[0]} task={r[1]} 시작={r[2]:.2f}s 끝={r[3]:.2f}s 토큰={r[4]}")


def flush_caches():
    """FLUSH=1: 워밍업이 끝난 뒤 서버의 KV 풀과 접두부 캐시를 비운다(/flush_cache). 측정 구간이 깨끗한(연속된) KV 슬롯과
    빈 캐시에서 시작한다. 커널, CUDA 그래프, 프로세스 상태는 그대로 데워진 채로 남는다."""
    for i in range(N_SERVERS):
        for attempt in range(20):
            try:
                req = urllib.request.Request(f"{URLS[i]}/flush_cache", data=b"", method="POST")
                with urllib.request.urlopen(req, timeout=30) as r:
                    log(f"flush_cache[{i}] -> {r.status} {r.read()[:60]!r}")
                break
            except Exception as e:      # 아직 도는 요청이 있으면 400. 잠깐 기다렸다 다시
                if attempt == 19:
                    log(f"flush_cache[{i}] failed: {e!r}")
                time.sleep(0.25)


def start_mps():
    """MPS=1: NVIDIA MPS 데몬을 띄운다. MPS 가 없으면 한 GPU 를 쓰는 여러 프로세스는 번갈아 가며(시분할) 돌지만,
    MPS 아래에서는 커널이 동시에 실행된다. N_SERVERS>1 과 같이 쓴다. 데몬을 못 띄우면 그대로(시분할) 진행한다."""
    import shutil
    exe = shutil.which("nvidia-cuda-mps-control")
    if exe is None:
        log("MPS: nvidia-cuda-mps-control not found in this container; continuing without MPS")
        return None
    base = os.path.join(os.environ.get("HOME", "/tmp"), "rco-mps")
    for sub in ("pipe", "log"):
        os.makedirs(os.path.join(base, sub), exist_ok=True)
    os.environ["CUDA_MPS_PIPE_DIRECTORY"] = os.path.join(base, "pipe")     # 서버 프로세스들이 물려받아 같은 데몬에 붙는다
    os.environ["CUDA_MPS_LOG_DIRECTORY"] = os.path.join(base, "log")
    r = subprocess.run([exe, "-d"], capture_output=True, text=True)
    if r.returncode != 0:
        log(f"MPS: daemon failed to start (rc={r.returncode}): {(r.stderr or r.stdout).strip()[:300]}; continuing without MPS")
        for k in ("CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_LOG_DIRECTORY"):
            os.environ.pop(k, None)
        return None
    log(f"MPS: daemon started ({exe}), pipe dir {os.environ['CUDA_MPS_PIPE_DIRECTORY']}")
    return exe


def stop_mps(exe):
    try:
        subprocess.run([exe], input="quit\n", capture_output=True, text=True, timeout=5)
    except Exception as e:
        log(f"MPS: quit failed: {e!r}")


def mps_report():
    """워밍업 뒤에 한 번: MPS 서버에 실제로 붙었는지 로그로 남긴다."""
    try:
        d = os.environ.get("CUDA_MPS_LOG_DIRECTORY", "")
        for name in ("control.log", "server.log"):
            path = os.path.join(d, name)
            if os.path.exists(path):
                tail = open(path, errors="replace").read().strip().splitlines()[-4:]
                log(f"MPS {name}: " + " | ".join(t[-160:] for t in tail))
    except Exception as e:
        log(f"MPS: log read failed: {e!r}")


def main():
    mps = start_mps() if os.environ.get("MPS", "0") == "1" else None
    try:
        _main()
    finally:
        if mps:
            stop_mps(mps)


def _main():
    cpus = int(os.environ.get("CPUS", "0"))      # 로컬 전용: 채점 서버(8 vCPU)를 흉내 낸다. 제출에는 넣지 않는다
    if cpus:
        keep = sorted(os.sched_getaffinity(0))[:cpus]
        os.sched_setaffinity(0, keep)            # 이 뒤에 뜨는 서버 프로세스 전부가 물려받는다
        log(f"CPUS={cpus}: affinity {keep}")
        slow = float(os.environ.get("CPUSLOW", "0") or 0)   # 로컬 측정 전용: 코어마다 방해 프로세스를 하나씩 붙여 느린 CPU 를 흉내 낸다
        if slow > 0:                                         # (각 코어 시간의 slow 비율을 가져간다. 제출에는 넣지 않는다)
            for c in keep:
                if os.fork() == 0:
                    try:
                        os.sched_setaffinity(0, [c])
                        on, off = 0.0005 * slow / max(1e-6, 1 - slow), 0.0005
                        while os.getppid() != 1:
                            t = time.perf_counter() + on
                            while time.perf_counter() < t:
                                pass
                            time.sleep(off)
                    finally:
                        os._exit(0)
            log(f"CPUSLOW={slow}: one duty-cycle spinner per core")
    if PRESCALE > 0:
        global _PS_POOL
        import multiprocessing
        _PS_POOL = multiprocessing.get_context("fork").Pool(PRESCALE)   # 서버를 띄우기 전, 작은 프로세스일 때 만든다
        log(f"SS_CLIENT_PRESCALE={PRESCALE}: client-side downscale pool started; caps {_PS_MAXPIX_BY_TASK} scale {_PS_SCALE_BY_TASK}; "
            f"server-side caps are turned off")
    servers = start_servers()
    try:
        t_boot = time.monotonic()
        wait_ready(servers)
        log(f"{N_SERVERS} server(s) ready in {time.monotonic() - t_boot:.0f} s")
        if DEV and os.path.exists(os.path.join(DEV, "manifest.jsonl")):
            n_warm = len(open(os.path.join(DEV, "manifest.jsonl")).read().split("\n")) if WARMUP == "all" else int(WARMUP)
            for p in range(WARMUP_PASSES):   # 로드 단계(시계 밖). 준비 제한 300초 안에 끝나야 한다
                t, st = time.monotonic(), {}
                run_manifest(DEV, limit=n_warm, stats=st, flip=WARMUP_FLIP)
                log(f"warm-up(flip={int(WARMUP_FLIP)}) pass {p + 1}/{WARMUP_PASSES} on {len(st['rows'])} dev crops: {time.monotonic() - t:.1f} s")
                report(f"warmup-{p + 1}", st)
            if os.environ.get("FLUSH", "0") == "1":
                flush_caches()
        if os.environ.get("CUDA_MPS_LOG_DIRECTORY"):
            mps_report()
        open(os.path.join(WORK, "READY"), "w").close()
        jobs, seen = os.path.join(WORK, "jobs"), set()
        while not os.path.exists(os.path.join(WORK, "STOP")):
            for name in sorted(os.listdir(jobs), key=lambda s: int(s.split("-")[0])):
                if name in seen:
                    continue
                job = os.path.join(jobs, name)
                t = time.monotonic()
                stats = {}
                results = run_manifest(job, stats=stats)
                with open(os.path.join(job, "predictions.jsonl"), "w") as f:
                    for cid, text in results:
                        f.write(json.dumps({"id": cid, "text": text}, ensure_ascii=False) + "\n")
                open(os.path.join(job, "DONE"), "w").close()
                log(f"{name}: {len(results)} crops in {time.monotonic() - t:.2f} s")
                report(name, stats)
                seen.add(name)
            time.sleep(0.001)
    finally:
        for server in servers:
            try:
                os.killpg(server.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


if __name__ == "__main__":
    main()
