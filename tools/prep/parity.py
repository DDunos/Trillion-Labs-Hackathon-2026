#!/usr/bin/env python
"""parity.py - 두 런의 출력이 같은지 비교한다.

    python parity.py --ref runs/r1_ref_spec --new runs/r2_base_natcache

- 페이지 단위: <stem>.md 를 비교 (공식 CLI 출력끼리도 비교 가능).
- 크롭 단위: 두 폴더에 crops.jsonl 이 있으면 (stem, idx) 로 맞춰 비교. 어느 크롭이 어디서 갈라졌는지 보여준다.
- 속도: 두 폴더에 summary.json 이 있으면 pages/s 배율을 같이 찍는다.

판정
  IDENTICAL : 모든 크롭(페이지)이 바이트 단위로 같다.
  NEAR      : 일부가 다르지만 유사도가 --near 이상이다. (bf16 동점 토큰 뒤바뀜 수준. 점수로 확인 필요)
  DIFFERENT : 그 밖. 최적화가 출력을 바꿨다.
"""
import argparse
import difflib
import json
from collections import defaultdict
from pathlib import Path


def sim(a, b):
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b, autojunk=len(a) + len(b) > 40000).ratio()


def first_diff(a, b, ctx=30):
    n = min(len(a), len(b))
    i = next((k for k in range(n) if a[k] != b[k]), n)
    lo = max(i - ctx, 0)
    return i, a[lo:i + ctx].replace("\n", "\\n"), b[lo:i + ctx].replace("\n", "\\n")


def load_crops(d):
    p = Path(d) / "crops.jsonl"
    if not p.exists():
        return None
    out = {}
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        out[(r["stem"], r["idx"])] = r
    return out


def compare(pairs, show, label):
    """pairs: list of (key, ref_text, new_text, group)."""
    n = len(pairs)
    if n == 0:
        print(f"[{label}] 비교할 항목 없음")
        return None
    exact, sims, chars, by_group, diffs = 0, 0.0, 0, defaultdict(lambda: [0, 0]), []
    for key, a, b, g in pairs:
        a, b = a or "", b or ""
        s = sim(a, b)
        w = max(len(a), len(b), 1)
        sims += s * w
        chars += w
        by_group[g][1] += 1
        if a == b:
            exact += 1
            by_group[g][0] += 1
        else:
            diffs.append((s, key, a, b))
    wsim = sims / chars
    print(f"[{label}] 일치 {exact}/{n} ({100 * exact / n:.1f}%)  글자 가중 유사도 {wsim:.5f}")
    if len(by_group) > 1:
        print("   " + "  ".join(f"{g}: {e}/{t}" for g, (e, t) in sorted(by_group.items())))
    for s, key, a, b in sorted(diffs, key=lambda x: x[0])[:show]:
        i, xa, xb = first_diff(a, b)
        print(f"   - {key} sim={s:.4f} len {len(a)}->{len(b)} 첫 차이 @{i}")
        print(f"       ref: ...{xa}...")
        print(f"       new: ...{xb}...")
    return {"n": n, "exact": exact, "exact_rate": exact / n, "weighted_sim": wsim,
            "by_group": {g: {"exact": e, "n": t} for g, (e, t) in by_group.items()},
            "worst": [{"key": str(k), "sim": round(s, 5)} for s, k, _, _ in sorted(diffs, key=lambda x: x[0])[:20]]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref", required=True)
    p.add_argument("--new", required=True)
    p.add_argument("--show", type=int, default=5, help="차이가 큰 순으로 보여줄 개수")
    p.add_argument("--near", type=float, default=0.999, help="NEAR 판정의 글자 가중 유사도 하한")
    p.add_argument("--out", help="리포트 json 경로 (기본: <new>/parity_vs_<ref 이름>.json)")
    a = p.parse_args()
    ref, new = Path(a.ref), Path(a.new)
    print(f"=== parity: ref={ref.name}  new={new.name} ===")
    report = {"ref": str(ref), "new": str(new)}

    # ---- 페이지 단위 ----
    rs = {f.stem: f for f in ref.glob("*.md")}
    nw = {f.stem: f for f in new.glob("*.md")}
    common = sorted(set(rs) & set(nw))
    if set(rs) ^ set(nw):
        print(f"[page] 경고: 한쪽에만 있는 페이지 {len(set(rs) ^ set(nw))} 개 (ref {len(rs)}, new {len(nw)})")
    report["page"] = compare([(s, rs[s].read_text(encoding="utf-8"), nw[s].read_text(encoding="utf-8"), "page")
                              for s in common], a.show, "page")

    # ---- 크롭 단위 ----
    rc, nc = load_crops(ref), load_crops(new)
    if rc is not None and nc is not None:
        keys = sorted(set(rc) & set(nc))
        if set(rc) ^ set(nc):
            print(f"[crop] 경고: 한쪽에만 있는 크롭 {len(set(rc) ^ set(nc))} 개. 레이아웃이 다르면 비교가 무의미하다.")
        moved = sum(1 for k in keys if rc[k]["bbox"] != nc[k]["bbox"])
        if moved:
            print(f"[crop] 경고: bbox 가 다른 크롭 {moved} 개. 두 런의 레이아웃이 다르다.")
        report["crop"] = compare([(k, rc[k]["text"], nc[k]["text"], rc[k]["task"]) for k in keys], a.show, "crop")
        fb = sum(1 for k in keys if nc[k].get("fallback"))
        if fb:
            print(f"[crop] 경고: new 쪽 {fb} 개 크롭이 slow 경로로 fallback 했다.")
    else:
        print("[crop] crops.jsonl 이 한쪽에 없어 크롭 단위 비교는 건너뜀")

    # ---- 속도 ----
    try:
        sr = json.load(open(ref / "summary.json"))
        sn = json.load(open(new / "summary.json"))
        if sr.get("pages_per_s") and sn.get("pages_per_s"):
            sp = sn["pages_per_s"] / sr["pages_per_s"]
            print(f"[speed] pages/s {sr['pages_per_s']} -> {sn['pages_per_s']}  ({sp:.2f}x)"
                  + ("" if sr.get("layout") == sn.get("layout") else "  [주의: layout live/cache 조건이 다름]")
                  + ("  [주의: profile 런 포함]" if sr.get("profile") or sn.get("profile") else ""))
            report["speedup"] = sp
    except FileNotFoundError:
        pass

    main_res = report.get("crop") or report.get("page")
    if main_res is None:
        verdict = "NO_DATA"
    elif main_res["exact_rate"] == 1.0:
        verdict = "IDENTICAL"
    elif main_res["weighted_sim"] >= a.near:
        verdict = "NEAR"
    else:
        verdict = "DIFFERENT"
    report["verdict"] = verdict
    print(f"=== 판정: {verdict} ===")
    out = Path(a.out) if a.out else new / f"parity_vs_{ref.name}.json"
    json.dump(report, open(out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
