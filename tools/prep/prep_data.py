#!/usr/bin/env python
"""prep_data.py - 체크포인트와 OmniDocBench 고정 서브셋을 내려받는다.

- 체크포인트: snapshot_download(local_dir=...) 로 받아서 block_diffusion.json 이 로컬 경로에 있게 한다.
  (infer_omnidocbench.py 는 os.path.join(checkpoint, "block_diffusion.json") 을 직접 연다)
- 데이터: GT json 을 받아 data_source 기준 층화 추출로 N 페이지를 고르고, 그 이미지들만 받는다.
  고른 항목만 담은 subset_gt.json 을 만든다 (모든 런이 같은 페이지 세트를 쓰게 고정).
"""
import argparse
import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_repo", required=True)
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--ds_repo", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--n_pages", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download

    # ---- 1) checkpoint ----
    ckpt = Path(a.ckpt_dir)
    if (ckpt / "block_diffusion.json").exists() and any(ckpt.glob("*.safetensors")):
        print(f"[ckpt] 이미 있음: {ckpt}")
    else:
        snapshot_download(a.ckpt_repo, local_dir=str(ckpt))
        print(f"[ckpt] 다운로드 완료: {ckpt}")
    print("[ckpt] block_diffusion.json =", json.load(open(ckpt / "block_diffusion.json")))

    # ---- 2) dataset subset ----
    data = Path(a.data_dir)
    img_dir = data / "images"
    raw = data / "raw"
    meta_p = data / "subset_meta.json"
    sub_p = data / "subset_gt.json"
    want = {"n_pages": a.n_pages, "seed": a.seed, "ds_repo": a.ds_repo}
    if meta_p.exists() and sub_p.exists() and json.load(open(meta_p)) == want:
        print(f"[data] 같은 설정의 서브셋이 이미 있음: {sub_p}")
        return
    img_dir.mkdir(parents=True, exist_ok=True)

    files = list_repo_files(a.ds_repo, repo_type="dataset")
    jsons = [f for f in files if f.endswith(".json") and "omnidocbench" in os.path.basename(f).lower()]
    if not jsons:
        raise SystemExit(f"[data] {a.ds_repo} 에서 OmniDocBench GT json 을 못 찾음. json 후보: "
                         f"{[f for f in files if f.endswith('.json')][:20]}")
    jsons.sort(key=lambda f: (os.path.basename(f) != "OmniDocBench.json", len(f)))
    gt_path = hf_hub_download(a.ds_repo, jsons[0], repo_type="dataset", local_dir=str(raw))
    print(f"[data] GT json = {jsons[0]}  (후보 {jsons})")
    gt = json.load(open(gt_path))
    print(f"[data] GT 페이지 수 = {len(gt)}")

    by_base = {os.path.basename(f): f for f in files if Path(f).suffix.lower() in IMG_EXT}

    groups = defaultdict(list)
    for e in gt:
        name = os.path.basename(e["page_info"]["image_path"])
        if name not in by_base:
            continue
        src = (e.get("page_info", {}).get("page_attribute", {}) or {}).get("data_source", "unknown")
        groups[src].append(e)
    rng = random.Random(a.seed)
    for k in sorted(groups):
        rng.shuffle(groups[k])
    picked, keys = [], sorted(groups)
    while len(picked) < a.n_pages and any(groups[k] for k in keys):
        for k in keys:                      # round-robin: 문서 유형이 골고루 들어가게
            if groups[k] and len(picked) < a.n_pages:
                picked.append(groups[k].pop())
    if not picked:
        raise SystemExit("[data] GT 의 이미지 파일명과 저장소 파일이 하나도 매칭되지 않음. 저장소 구조 확인 필요.")

    cnt = defaultdict(int)
    for i, e in enumerate(picked):
        name = os.path.basename(e["page_info"]["image_path"])
        src = (e.get("page_info", {}).get("page_attribute", {}) or {}).get("data_source", "unknown")
        cnt[src] += 1
        dst = img_dir / name
        if not dst.exists():
            got = hf_hub_download(a.ds_repo, by_base[name], repo_type="dataset", local_dir=str(raw))
            shutil.copy2(got, dst)
        if (i + 1) % 10 == 0:
            print(f"[data] 이미지 {i + 1}/{len(picked)}", flush=True)

    json.dump(picked, open(sub_p, "w"), ensure_ascii=False)
    json.dump(want, open(meta_p, "w"))
    print(f"[data] 서브셋 {len(picked)} 페이지 -> {sub_p}")
    print("[data] data_source 분포:", dict(cnt))


if __name__ == "__main__":
    main()
