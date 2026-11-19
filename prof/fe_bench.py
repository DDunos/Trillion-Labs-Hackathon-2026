"""전처리 한 건(HF 프로세서 호출)의 시간과 출력 동일성을 CPU 에서 잰다: 기본 vs SS_MM_VALCACHE. (GPU 불필요)"""
import os, sys, json, io, time, cProfile, pstats
import torch; torch.set_num_threads(1)
from PIL import Image
from transformers import AutoProcessor
W = "/opt/gravityocr/weights"; D = "/devset"
proc = AutoProcessor.from_pretrained(W)
print("processor:", type(proc).__name__, type(proc.image_processor).__name__)
items = [json.loads(l) for l in open(D + "/manifest.jsonl")][:120]
ims = []
cap = {"text": 80000, "formula": 80000, "table": 401408}
src = open("/eng/gravityocr/sglang/python/sglang/srt/multimodal/processors/glm4v.py").read()
a = src.index("def _ss_downscale"); b = src.index("class Glm4vImageProcessor"); ns = {"os": os, "_SS_MM_SCALE_MINPIX": 0}; exec(src[a:b], ns)
for m in items:
    im = Image.open(D + "/" + m["image"]).convert("RGB"); ims.append((ns["_ss_downscale"](im, 1.0, cap[m["task"]]), m["prompt"]))
def run():
    outs = []
    for im, pr in ims:
        text = "<|begin_of_image|><|image|><|end_of_image|>" + pr
        r = proc(text=[text], padding=True, return_tensors="pt", images=[im], device="cpu")
        outs.append(r)
    return outs
run()
t = time.perf_counter(); base = run(); tb = (time.perf_counter() - t) / len(ims)
pr = cProfile.Profile(); pr.enable(); run(); pr.disable()
st = pstats.Stats(pr); st.sort_stats("cumulative")
import io as _io; s = _io.StringIO(); st.stream = s; st.print_stats(38); print("\n".join(l[:150] for l in s.getvalue().splitlines()[4:50]))
os.environ["SS_MM_VALCACHE"] = "1"; a = src.index("_SS_MM_VALCACHE ="); b = src.index("def _ss_task"); exec(src[a:b], {"os": os})
run(); t = time.perf_counter(); new = run(); tn = (time.perf_counter() - t) / len(ims)
same = all(set(x.keys()) == set(y.keys()) and all(torch.equal(x[k], y[k]) if isinstance(x[k], torch.Tensor) else x[k] == y[k] for k in x.keys()) for x, y in zip(base, new))
print(f"HF 프로세서 호출: 기본 {tb*1e3:.2f} ms/건 -> VALCACHE {tn*1e3:.2f} ms/건, 출력 동일: {same}, keys {list(base[0].keys())}")
