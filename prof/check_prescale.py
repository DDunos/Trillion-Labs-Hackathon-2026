"""클라이언트 사전 축소(serve.py _ps_work) 결과가 서버의 _ss_downscale 결과와 픽셀 단위로 같은지 dev 전체에서 확인 (CPU 전용)."""
import os, sys, json, io, re, importlib.util, time
os.environ.update(SS_MM_MAXPIX_TEXT="80000", SS_MM_MAXPIX_FORMULA="80000", SS_MM_MAXPIX_TABLE="401408", TRACK2_DIR="/tmp")
from PIL import Image
src = open("/eng/gravityocr/sglang/python/sglang/srt/multimodal/processors/glm4v.py").read()
a = src.index("_SS_MM_THREADS ="); b = src.index("class Glm4vImageProcessor")
ns = {"os": os}; exec(src[a:b], ns)          # 서버 쪽 _ss_task / _ss_downscale / 상한 표 (원본 코드 그대로)
spec = importlib.util.spec_from_file_location("serve_eng", "/eng/serve.py"); sv = importlib.util.module_from_spec(spec); spec.loader.exec_module(sv)
D = "/devset"; n = same = resized = 0; t_srv = t_cli = 0.0; bytes_in = bytes_out = 0
for flip in (False, True):
  for m in map(json.loads, open(D + "/manifest.jsonl")):
    p = D + "/" + m["image"]
    # 서버 경로: (flip 이면 클라이언트가 만든 뒤집힌 PNG) -> open -> RGB -> _ss_downscale
    raw = sv._flipped_png(p) if flip else open(p, "rb").read()
    t = time.perf_counter(); im = Image.open(io.BytesIO(raw))
    if im.mode != "RGB": im = im.convert("RGB")
    tk = ns["_ss_task"](m["prompt"]); ref = ns["_ss_downscale"](im, ns["_SS_MM_SCALE_BY_TASK"][tk], ns["_SS_MM_MAXPIX_BY_TASK"][tk]); ref.load(); t_srv += time.perf_counter() - t
    # 클라이언트 경로 -> 서버(상한 꺼짐): open -> RGB
    t = time.perf_counter(); out = sv._ps_work((p, m["prompt"], flip)); t_cli += time.perf_counter() - t
    got = Image.open(io.BytesIO(out))
    if got.mode != "RGB": got = got.convert("RGB")
    n += 1; bytes_in += len(raw); bytes_out += len(out)
    resized += ref.size != im.size
    same += (got.size == ref.size and got.tobytes() == ref.tobytes())
print(f"n={n} (정방향+뒤집기) 픽셀 동일 {same} / 줄어든 것 {resized} | 서버 방식 디코드+리사이즈 {t_srv/n*1e3:.2f}ms/장, 클라이언트 작업 {t_cli/n*1e3:.2f}ms/장 | 보낸 바이트 {bytes_in/n/1024:.0f}KB -> {bytes_out/n/1024:.0f}KB")
