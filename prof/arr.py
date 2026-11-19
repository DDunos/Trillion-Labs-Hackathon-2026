#!/usr/bin/env python3
"""arr.py <tag>... : 실행별 서버별 도착 곡선(측정 구간의 [ss-arr]), 전처리 통계, 전체 시간 한 줄 요약."""
import sys, os, re, json
for tag in sys.argv[1:]:
    out = os.path.expanduser(f"~/runs/q_{tag}/output")
    try: walls = json.load(open(f"{out}/metadata.json"))["wall_times"]
    except Exception: walls = []
    print(f"## {tag}: wall {['%.2f' % w for w in walls]}")
    for i in (1, 2, 3):
        f = f"{out}/team_process_{i}.log"
        if not os.path.exists(f): continue
        L = open(f, errors="replace").read().splitlines()
        # 측정 구간 = 마지막 warm-up 줄 이후
        k = max((j for j, l in enumerate(L) if "warm-up(flip" in l), default=0)
        arr = {}
        cur = [dict(), dict()]; order = []
        for l in L[k:]:
            m = re.match(r"\[ss-arr\] n=(\d+) t=([\d.]+)s", l)
            if m:
                n, t = int(m.group(1)), float(m.group(2))
                s = 0 if n not in cur[0] else 1      # 같은 n 이 두 번 나오면 두 번째 서버
                cur[s][n] = t
        mm = [re.search(r"load=([\d.]+)ms.*proc=([\d.]+)ms.*= (\d+) req/s", l) for l in L[k:] if "[ss-mm] n=" in l]
        mm = [x.groups() for x in mm if x]
        fail = sum(1 for l in L[k:] if "failed (try" in l)
        st = [l for l in L[k:] if "1-test: n=" in l]
        emp = re.search(r"retried=(\d+) empty=(\d+)", st[-1]).groups() if st else ("?", "?")
        a = sorted(cur[0].get(n, 9) for n in (200,)), sorted(cur[1].get(n, 9) for n in (200,))
        f1 = " | ".join("서버%s: " % "AB"[s] + " ".join(f"n{n}@{cur[s][n]:.2f}s" for n in sorted(cur[s])) for s in (0, 1))
        print(f"  run {i}: {f1}")
        print(f"         전처리 [load ms, proc ms, req/s] {mm} | 실패 로그 {fail}, retried={emp[0]} empty={emp[1]}")
