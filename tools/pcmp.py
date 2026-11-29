#!/usr/bin/env python3
"""pcmp.py <runA>[:n] <runB>[:n] : 두 quick 실행의 예측을 id별로 비교 (다른 크롭 수, 과제별)."""
import json, sys, os, collections
def load(spec):
    tag, _, n = spec.partition(":")
    p = os.path.expanduser(f"~/runs/q_{tag}/output/predictions_test_{n or 1}.jsonl")
    return {r["id"]: r for r in map(json.loads, open(p))}
a, b = load(sys.argv[1]), load(sys.argv[2])
key = [k for k in next(iter(a.values())) if k not in ("id",)]
man = {m["id"]: m for m in map(json.loads, open(os.path.expanduser("~/dev-set/manifest.jsonl")))}
d = collections.Counter(); ids = []
for i in a:
    if i not in b or any(a[i].get(k) != b[i].get(k) for k in key):
        d[man.get(i, {}).get("task", "?")] += 1; ids.append(i)
print(f"{sys.argv[1]} vs {sys.argv[2]}: n={len(a)}/{len(b)} 다른 크롭 {len(ids)} {dict(d)} keys={key}")
if "-v" in sys.argv: print("\n".join(ids))
