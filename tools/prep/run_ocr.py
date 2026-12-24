#!/usr/bin/env python
"""run_ocr.py - GravityOCR 측정 러너 (베이스라인 / 패리티용 크롭 출력 / 단계별 프로파일).

src/infer_omnidocbench.py 의 main() 루프를 그대로 따르되 다음을 추가한다.
  * 크롭 단위 출력(crops.jsonl): 패리티 비교를 페이지가 아니라 크롭 단위로 할 수 있다.
  * 크롭 단위 시간, 토큰, forward 수 기록.
  * --profile: 전처리 / 비전 인코딩 / 마스크 생성 / 디코더 prefill / 디코더 라운드 / lm_head / 기타 로 분해.
  * 조용한 fallback 감지: 원본 sampler 는 예외가 나면 경고 한 줄만 찍고 model.generate()(느린 디퓨전,
    출력도 다름)로 넘어간다. 그 크롭 수를 세서 summary 에 남긴다.
  * --patch my_opt.py: 러너를 고치지 않고 최적화를 주입한다 (아래 load_patch 참고).

샘플러 구성은 infer_omnidocbench.make_sampler 를 그대로 호출하므로 공식 CLI 와 같은 코드 경로다.
dynamo / fused-flex 설정도 main() 과 같게 맞춘다 (--flex default).
"""
import argparse
import importlib.util
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

pc = time.perf_counter
STAGES = ("preprocess", "vision", "mask_build", "dec_prefill", "dec_rounds", "lm_head")


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True, help="GravityOCR 저장소 루트")
    p.add_argument("--checkpoint", required=True, help="block_diffusion.json 이 있는 로컬 체크포인트 폴더")
    p.add_argument("--gt", required=True, help="OmniDocBench GT json (서브셋)")
    p.add_argument("--images_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--sampler", default="natcache",
                   choices=["natcache", "spec", "spec_uncached", "diffusion"],
                   help="natcache=--spec_natcache, spec=--spec(prefix cache, AR greedy 와 바이트 동일), "
                        "spec_uncached=--spec_uncached, diffusion=model.generate()")
    p.add_argument("--flex", default="default", choices=["default", "fused", "eager"],
                   help="default=main() 과 동일(spec/spec_uncached 만 fused), fused=enable_fused_flex 강제, "
                        "eager=torch._dynamo 비활성(--no_dynamo)")
    p.add_argument("--max_long_side", type=int, default=99999)
    p.add_argument("--draft_steps", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--warmup_pages", type=int, default=1, help="시간 집계에서 제외할 앞쪽 페이지 수 (CLI 는 1)")
    p.add_argument("--layout_cache", help="{stem: [region dicts]} json. 주면 PP-DocLayout 을 건너뛴다")
    p.add_argument("--save_layout_cache", help="이번 런의 레이아웃 결과를 이 경로에 저장")
    p.add_argument("--profile", action="store_true", help="단계별 시간 분해 (sync 가 추가되어 총 시간은 약간 늘어난다)")
    p.add_argument("--patch", help="apply(model, io, args) 를 정의한 파이썬 파일")
    return p.parse_args()


class _ProcProxy:
    """model.processor 를 감싸 전처리(리사이즈, 패치화, 토크나이즈) 시간을 잰다. CPU 작업이라 sync 불필요."""

    def __init__(self, proc, prof):
        self._p, self._prof = proc, prof

    def __call__(self, *a, **k):
        t = pc()
        try:
            return self._p(*a, **k)
        finally:
            self._prof.add("preprocess", pc() - t)

    def apply_chat_template(self, *a, **k):
        t = pc()
        try:
            return self._p.apply_chat_template(*a, **k)
        finally:
            self._prof.add("preprocess", pc() - t)

    def __getattr__(self, name):
        return getattr(self._p, name)


class Profiler:
    def __init__(self, sync):
        self.sync = sync
        self.cur = None
        self.outside = defaultdict(float)
        self._t = None
        self._T = -1
        self._t_head = None
        self.installed = []

    # ---- 크롭 경계 ----
    def begin(self):
        self.cur = {"stages": defaultdict(float), "n_fwd": 0, "prefill_T": -1, "round_T_sum": 0}

    def end(self):
        c, self.cur = self.cur, None
        return c

    def add(self, key, dt):
        (self.cur["stages"] if self.cur is not None else self.outside)[key] += dt

    def timed(self, key, fn):
        def wrapper(*a, **k):
            self.sync()
            t = pc()
            try:
                return fn(*a, **k)
            finally:
                self.sync()
                self.add(key, pc() - t)
        return wrapper

    # ---- 디코더 스택: 첫 레이어 진입 ~ 마지막 레이어 종료 ----
    def _pre(self, module, args, kwargs):
        x = args[0] if args else next(iter(kwargs.values()), None)
        self._T = int(x.shape[1]) if hasattr(x, "shape") and len(x.shape) >= 2 else -1
        self.sync()
        self._t = pc()

    def _post(self, module, args, output):
        self.sync()
        dt = pc() - self._t
        c = self.cur
        if c is None:
            self.outside["dec_rounds"] += dt
            return
        if c["n_fwd"] == 0:                 # 크롭의 첫 forward = 비전+프롬프트 prefix 를 통째로 태우는 prefill
            c["stages"]["dec_prefill"] += dt
            c["prefill_T"] = self._T
        else:
            c["stages"]["dec_rounds"] += dt
            c["round_T_sum"] += max(self._T, 0)
        c["n_fwd"] += 1

    def _head_pre(self, module, args):
        self.sync()
        self._t_head = pc()

    def _head_post(self, module, args, output):
        self.sync()
        self.add("lm_head", pc() - self._t_head)

    def install(self, model):
        mm = model.mm_model
        mm.get_image_features = self.timed("vision", mm.get_image_features)
        self.installed.append("vision(get_image_features)")
        model.processor = _ProcProxy(model.processor, self)
        self.installed.append("preprocess(processor)")
        layers = model.text_model.layers
        layers[0].register_forward_pre_hook(self._pre, with_kwargs=True)
        layers[-1].register_forward_hook(self._post)
        self.installed.append(f"decoder({len(layers)} layers)")
        model.glm.lm_head.register_forward_pre_hook(self._head_pre)
        model.glm.lm_head.register_forward_hook(self._head_post)
        self.installed.append("lm_head")
        # flex BlockMask 생성: 모듈 전역 이름을 바꿔치기한다 (from ... import create_block_mask 로 바인딩됨)
        for modname in ("models.glm_ocr_dllm", "fast_sampling", "fast_sampling_batched"):
            mod = sys.modules.get(modname)
            if mod is not None and hasattr(mod, "create_block_mask"):
                mod.create_block_mask = self.timed("mask_build", mod.create_block_mask)
                self.installed.append(f"mask_build({modname})")


def load_patch(path, model, io, args):
    """패치 파일 규약:

        def apply(model, io, args):
            # model: GlmOcrBlockDiffusion, io: infer_omnidocbench 모듈, args: 러너 인자
            # 여기서 모델을 수정한다 (compile, 양자화, 메서드 교체 등).
            # 디코딩 함수를 통째로 바꾸려면 sample(model, crop, prompt, max_new_tokens) -> str 을 반환한다.
            return None
    """
    spec = importlib.util.spec_from_file_location("hk_patch", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = mod.apply(model, io, args)
    print(f"[patch] {path} 적용" + (" (sampler 교체)" if callable(out) else ""), flush=True)
    return out if callable(out) else None


def main():
    args = get_args()
    repo = Path(args.repo)
    sys.path.insert(0, str(repo / "src"))

    import torch
    from PIL import Image

    # ---- main() 과 같은 dynamo / flex 설정 ----
    if args.flex == "eager":
        torch._dynamo.config.disable = True
        print("[flex] eager (torch._dynamo 비활성)", flush=True)
    import infer_omnidocbench as io
    if args.flex == "fused" or (args.flex == "default" and args.sampler in ("spec", "spec_uncached")):
        from fast_sampling import enable_fused_flex
        enable_fused_flex(dynamic=True)
        print("[flex] enable_fused_flex(dynamic=True)", flush=True)
    elif args.flex == "default":
        print("[flex] default (main() 과 동일: 이 sampler 는 fused 를 켜지 않음)", flush=True)

    has_cuda = torch.cuda.is_available()
    device = "cuda" if has_cuda else "cpu"

    def sync():
        if has_cuda:
            torch.cuda.synchronize()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 모델 로드 (main() 과 동일) ----
    try:
        bd_cfg = json.load(open(Path(args.checkpoint) / "block_diffusion.json"))
    except Exception:
        bd_cfg = {}
    bd_size = bd_cfg.get("bd_size", 32)
    t_load = pc()
    from models.glm_ocr_dllm import GlmOcrBlockDiffusion
    model = GlmOcrBlockDiffusion(model_id=args.checkpoint, bd_size=bd_size, dtype=torch.bfloat16).to(device)
    if bd_cfg.get("loop_enabled"):
        model.loop_enabled = True
        model.loop_start = bd_cfg.get("loop_start", model.loop_start)
        model.loop_n_m = bd_cfg.get("loop_n_m", model.loop_n_m)
        model.loop_smax = bd_cfg.get("loop_smax", model.loop_smax)

    layout_cache = json.load(open(args.layout_cache)) if args.layout_cache else None
    layout = None if layout_cache is not None else io.LayoutDetector(device)
    sync()
    load_s = pc() - t_load
    print(f"[load] {load_s:.1f}s  bd_size={bd_size} device={device} "
          f"layout={'cache' if layout_cache is not None else 'live'}", flush=True)

    ns = SimpleNamespace(
        threshold=0.99, temperature=0.0, top_p=0.95, max_long_side=args.max_long_side,
        draft_steps=args.draft_steps, fast=False, batch_size=1,
        spec=args.sampler == "spec", spec_natcache=args.sampler == "natcache",
        spec_uncached=args.sampler == "spec_uncached",
    )
    n_stats_before = len(io.SPEC_STATS)
    sample = io.make_sampler(ns)                       # fast_sampling 은 여기서 lazy import 된다
    st = io.SPEC_STATS[-1] if len(io.SPEC_STATS) > n_stats_before else None

    custom = load_patch(args.patch, model, io, args) if args.patch else None
    if custom is not None:
        sample, st = custom, None

    prof = None
    if args.profile:
        prof = Profiler(sync)
        prof.install(model)                            # make_sampler / patch 이후에 설치해야 모듈 패치가 먹는다
        print("[profile] hooks:", ", ".join(prof.installed), flush=True)

    items = io.resolve_image_list(SimpleNamespace(image=None, omnidocbench_gt=args.gt, images_dir=args.images_dir))
    items = sorted(items, key=lambda x: x[1])
    if args.limit:
        items = items[: args.limit]
    print(f"[run] {len(items)} pages -> {out_dir} sampler={args.sampler} flex={args.flex} "
          f"profile={bool(prof)}", flush=True)

    def snap():
        if st is None:
            return None
        return {k: st.get(k, 0) for k in ("draft_fwd", "verify_fwd", "commit_fwd", "tokens", "rounds", "regions")}

    saved_layout, pages, crops_f = {}, [], open(out_dir / "crops.jsonl", "w", encoding="utf-8")
    for n, (img_path, stem) in enumerate(items):
        t = pc()
        page = Image.open(img_path).convert("RGB")
        open_s = pc() - t

        sync()
        t0 = pc()
        if layout_cache is not None:
            if stem not in layout_cache:
                raise KeyError(f"page '{stem}' 가 layout cache 에 없음")
            regions = [dict(d) for d in layout_cache[stem]]
            layout_s = 0.0
        else:
            regions = layout.detect(page)
            sync()
            layout_s = pc() - t0
        saved_layout[stem] = [dict(d) for d in regions]
        for det in regions:
            det["native_label"] = det["label"]

        crop_recs = []
        for i, det in enumerate(regions):
            if det["task_type"] == "skip":
                det["content"] = None
                continue
            crop = page.crop(tuple(det["bbox"]))
            before = snap()
            if prof:
                prof.begin()
            sync()
            c0 = pc()
            txt = sample(model, crop, io.TASK_PROMPTS[det["task_type"]],
                         io.MAX_NEW_TOKENS.get(det["task_type"], 512))
            sync()
            sec = pc() - c0
            pr = prof.end() if prof else None
            det["content"] = txt
            rec = {"stem": stem, "idx": i, "task": det["task_type"], "label": det["label"],
                   "bbox": list(det["bbox"]), "w": crop.size[0], "h": crop.size[1],
                   "sec": round(sec, 5), "text": txt}
            if before is not None:
                after = snap()
                d = {k: after[k] - before[k] for k in after}
                rec.update(tokens=d["tokens"], rounds=d["rounds"],
                           n_fwd=d["draft_fwd"] + d["verify_fwd"] + d["commit_fwd"],
                           fallback=d["regions"] == 0)      # 통계가 안 올랐으면 except 로 빠져 slow 경로를 탄 것
            else:
                rec.update(tokens=len(model.tokenizer(txt or "", add_special_tokens=False)["input_ids"]),
                           rounds=None, n_fwd=None, fallback=False)
            if pr is not None:
                stg = {k: round(pr["stages"].get(k, 0.0), 5) for k in STAGES}
                stg["other"] = round(max(sec - sum(stg.values()), 0.0), 5)
                rec.update(stages=stg, hook_fwd=pr["n_fwd"], prefill_T=pr["prefill_T"],
                           round_T_mean=round(pr["round_T_sum"] / max(pr["n_fwd"] - 1, 1), 1))
            crop_recs.append(rec)
            crops_f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        t = pc()
        markdown = io.assemble_page(regions)
        asm_s = pc() - t
        sync()
        dt = pc() - t0
        (out_dir / f"{stem}.md").write_text(markdown, encoding="utf-8")
        pages.append({"stem": stem, "sec": dt, "open_s": open_s, "layout_s": layout_s, "assemble_s": asm_s,
                      "regions": len(regions), "crops": crop_recs, "chars": len(markdown)})
        print(f"[{n + 1}/{len(items)}] {stem}: {len(regions)} regions, {len(crop_recs)} crops, "
              f"{len(markdown)} chars, {dt:.2f}s", flush=True)
    crops_f.close()

    if args.save_layout_cache:
        json.dump(saved_layout, open(args.save_layout_cache, "w"), ensure_ascii=False)
        print(f"[layout] cache 저장 -> {args.save_layout_cache}", flush=True)

    # ---- 집계 (warmup 페이지 제외) ----
    timed = pages[args.warmup_pages:] if len(pages) > args.warmup_pages else pages
    crops = [c for pg in timed for c in pg["crops"]]
    infer_s = sum(pg["sec"] for pg in timed)
    crop_s = sum(c["sec"] for c in crops)
    tokens = sum(c["tokens"] or 0 for c in crops)
    fwd = sum(c["n_fwd"] or 0 for c in crops)
    by_task = defaultdict(lambda: {"crops": 0, "sec": 0.0, "tokens": 0})
    for c in crops:
        b = by_task[c["task"]]
        b["crops"] += 1
        b["sec"] += c["sec"]
        b["tokens"] += c["tokens"] or 0
    stage = {"image_open(not in page time)": sum(pg["open_s"] for pg in timed),
             "layout": sum(pg["layout_s"] for pg in timed),
             "assemble": sum(pg["assemble_s"] for pg in timed)}
    if prof:
        for k in STAGES + ("other",):
            stage[k] = sum(c["stages"][k] for c in crops)
    else:
        stage["ocr_crops(total)"] = crop_s

    all_crops = [c for pg in pages for c in pg["crops"]]
    summary = {
        "sampler": args.sampler, "flex": args.flex, "profile": bool(prof), "patch": args.patch,
        "max_long_side": args.max_long_side, "layout": "cache" if layout_cache is not None else "live",
        "pages_total": len(pages), "pages_timed": len(timed),
        "infer_seconds": round(infer_s, 3),
        "pages_per_s": round(len(timed) / infer_s, 4) if infer_s else None,
        "page_sec_median": round(statistics.median(pg["sec"] for pg in timed), 3) if timed else None,
        "crops": len(crops), "crop_seconds": round(crop_s, 3),
        "tokens": tokens, "total_fwd": fwd or None,
        "tokens_per_fwd": round(tokens / fwd, 3) if fwd else None,
        "decode_tok_per_s": round(tokens / crop_s, 1) if crop_s else None,
        "fallback_crops": sum(1 for c in all_crops if c.get("fallback")),
        "sampler_warned": bool(st.get("warned")) if st is not None else False,
        "stage_seconds": {k: round(v, 3) for k, v in stage.items()},
        "by_task": {k: {"crops": v["crops"], "sec": round(v["sec"], 3), "tokens": v["tokens"]}
                    for k, v in by_task.items()},
        "load_seconds": round(load_s, 1),
        "env": {"torch": torch.__version__, "cuda": torch.version.cuda if has_cuda else None,
                "gpu": torch.cuda.get_device_name(0) if has_cuda else "cpu",
                "transformers": __import__("transformers").__version__,
                "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if has_cuda else None},
    }
    json.dump(summary, open(out_dir / "summary.json", "w"), ensure_ascii=False, indent=1)
    print(f"[perf] pages/s={summary['pages_per_s']} (timed {len(timed)} pages, {infer_s:.1f}s)  "
          f"tok/fwd={summary['tokens_per_fwd']}  decode tok/s={summary['decode_tok_per_s']}  "
          f"max_mem={summary['env']['max_mem_gb']}GB", flush=True)
    if summary["fallback_crops"] or summary["sampler_warned"]:
        print(f"[WARN] sampler 가 {summary['fallback_crops']} 개 크롭에서 slow 경로로 fallback 했다. "
              f"이 런의 속도와 출력은 믿으면 안 된다. 위 로그의 '->slow]' 줄에서 예외를 확인할 것.", flush=True)
    if prof and crops and not any(c.get("hook_fwd") for c in crops):
        print("[WARN] 디코더 hook 이 한 번도 불리지 않았다. 이 경로는 layers 를 모듈 호출로 쓰지 않는 것 같다. "
              "dec_* 값은 0 이고 그 시간은 other 에 들어가 있다.", flush=True)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
