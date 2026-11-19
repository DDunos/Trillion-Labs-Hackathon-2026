#!/usr/bin/env python3
"""arep.py <tag> [ref_tag] : 입장 제한 실험 한 건 요약 (시간, 배치 추이, 라운드 수, retract/KV/오류 로그, 출력 차이)."""
import sys, os, re, json, subprocess, collections, statistics as st
tag = sys.argv[1]; ref = sys.argv[2] if len(sys.argv) > 2 else None
out = os.path.expanduser(f"~/runs/q_{tag}/output")
try: m = json.load(open(f"{out}/metadata.json")); print(f"## {tag}: wall {m['wall_times']}")
except Exception as e: print(f"## {tag}: metadata 없음 ({e})")
for i in (1, 2, 3):
    f = f"{out}/team_process_{i}.log"
    if not os.path.exists(f): continue
    L = open(f, errors="replace").read().splitlines()
    bad = collections.Counter()
    for l in L:
        for k in ("Retract", "retract", "KV cache pool is full", "out of memory", "OOM", "Traceback", "RuntimeError", "illegal memory", "CUDA error", "pre-launched draft discarded"):
            if k in l: bad[k] += 1
    ready = [l for l in L if "READY" in l or "warm-up" in l][-2:]
    stats = [l for l in L if "1-test: n=" in l]
    print(f" run {i}: {stats[-1][20:150] if stats else 'stats 없음'}")
    print(f"   로그 경고/오류: {dict(bad) or '없음'}")
    ev = collections.defaultdict(list)
    for l in L:
        p = l.split()
        try:
            if l.startswith("[rl] ") and len(p) == 7: ev[p[1]].append(("d", float(p[2]), int(p[3]), sum(int(x) for x in p[4].split(","))))
            elif l.startswith("[rl-p] ") and len(p) == 5: ev[p[1]].append(("p", float(p[2]), int(p[3]), int(p[4])))
        except Exception: pass
    for pid, e in sorted(ev.items()):
        s = 0; lastp = None
        for k in range(len(e)):
            if e[k][0] == "p":
                if lastp is not None and e[k][1] - lastp > 1.0: s = k
                lastp = e[k][1]
        e = e[s:]; t0 = e[0][1]
        d = [x for x in e if x[0] == "d"]; p = [x for x in e if x[0] == "p"]
        tp = sum(b[1] - a[1] for a, b in zip(e, e[1:]) if b[0] == "p"); td = sum(b[1] - a[1] for a, b in zip(e, e[1:]) if b[0] == "d")
        big = [x[2] for x in d if x[2] > 64]
        tb = collections.defaultdict(lambda: [0, 0, 0])
        for x in e:
            k = int((x[1] - t0) / 0.5)
            if x[0] == "d": tb[k][0] += x[2]; tb[k][1] += 1
            else: tb[k][2] += x[2]
        print(f"   srv {pid}: 길이 {e[-1][1]-t0:.2f}s | 프리필 {len(p)}배치 {tp:.2f}s | 디코드 {len(d)}라운드 {td:.2f}s, 최대 bs {max(x[2] for x in d)}, bs>64 라운드 {len(big)}, 커밋 토큰 {sum(x[3] for x in d)}")
        print("      0.5s별 [평균bs/라운드/프리필요청]: " + " ".join(f"{v[0]/max(v[1],1):.0f}/{v[1]}/{v[2]}" for k, v in sorted(tb.items())))
if ref:
    for i in (1, 2):
        if os.path.exists(f"{out}/predictions_test_{i}.jsonl"):
            print("   " + subprocess.run(["python3", os.path.expanduser("~/eng/pcmp.py"), f"{ref}:1", f"{tag}:{i}"], capture_output=True, text=True).stdout.strip())
            print("   " + subprocess.run(["python3", os.path.expanduser("~/eng/score_quick.py"), tag, str(i)], capture_output=True, text=True).stdout.strip())
