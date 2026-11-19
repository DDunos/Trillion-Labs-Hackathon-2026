"""서버 전처리 한 건 전체(b64 -> PNG 디코드 -> RGB -> _ss_downscale -> HF 프로세서 -> bf16)를 CPU 에서 잰다. VALCACHE 는 env 로."""
import os, sys, json, io, time, base64
import torch; torch.set_num_threads(1)
from PIL import Image
from transformers import AutoProcessor
D = "/devset"; proc = AutoProcessor.from_pretrained("/opt/gravityocr/weights")
src = open("/eng/gravityocr/sglang/python/sglang/srt/multimodal/processors/glm4v.py").read()
a = src.index("_SS_MM_THREADS ="); b = src.index("class Glm4vImageProcessor"); ns = {"os": os}; exec(src[a:b], ns)
items = [json.loads(l) for l in open(D + "/manifest.jsonl")]
raws = [(base64.b64encode(open(D + "/" + m["image"], "rb").read()).decode(), m["prompt"]) for m in items]
def run():
    tl = tp = 0.0
    for b64, pr in raws:
        t0 = time.perf_counter()
        im = Image.open(io.BytesIO(base64.b64decode(b64)))
        if im.mode != "RGB": im = im.convert("RGB")
        tk = ns["_ss_task"](pr); im = ns["_ss_downscale"](im, ns["_SS_MM_SCALE_BY_TASK"][tk], ns["_SS_MM_MAXPIX_BY_TASK"][tk])
        t1 = time.perf_counter()
        r = proc(text=["<|begin_of_image|><|image|><|end_of_image|>" + pr], padding=True, return_tensors="pt", images=[im], device="cpu")
        pv = r["pixel_values"].to(torch.bfloat16)
        t2 = time.perf_counter(); tl += t1 - t0; tp += t2 - t1
    return tl / len(raws) * 1e3, tp / len(raws) * 1e3
run(); r = [run() for _ in range(3)]
print(sys.argv[1] if len(sys.argv) > 1 else "", "load(디코드+리사이즈) %.2f ms  proc(HF+bf16) %.2f ms  합 %.2f ms/건" % (min(x[0] for x in r), min(x[1] for x in r), min(sum(x) for x in r)))
