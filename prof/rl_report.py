#!/usr/bin/env python3
"""rl_report.py <team_process log> [K]: SS_ROUNDLOG=1 로그 요약 (측정 구간 = 서버별 마지막 라운드 묶음)."""
import sys, collections, statistics as st
K = int(sys.argv[2]) if len(sys.argv) > 2 else 25
ev = collections.defaultdict(list)
for l in open(sys.argv[1], errors="replace"):
    try:
      if l.startswith("[rl] "):
        p = l.split()
        assert len(p) == 7
        ev[p[1]].append(("d", float(p[2]), int(p[3]), [int(x) for x in p[4].split(",")], p[5].split(","), [int(x) for x in p[6].split(",")]))
      elif l.startswith("[rl-p] "):
        p = l.split()
        assert len(p) == 5
        ev[p[1]].append(("p", float(p[2]), int(p[3]), int(p[4])))
    except Exception:
        pass
allc = collections.defaultdict(collections.Counter)
for pid, e in ev.items():
    # 마지막 묶음: 1.5초 넘는 공백 뒤
    s = 0; lastp = None   # 측정 구간 시작 = 직전 프리필로부터 1초 넘게 지난 뒤의 프리필 (워밍업 꼬리와 구분)
    for i in range(len(e)):
        if e[i][0] == "p":
            if lastp is not None and e[i][1] - lastp > 1.0: s = i
            lastp = e[i][1]
    e = e[s:]
    t0 = e[0][1]
    print(f"== server pid {pid}: 측정 구간 이벤트 {len(e)}개, 길이 {e[-1][1]-t0:.3f}s (첫 이벤트 기준)")
    npf = sum(1 for x in e if x[0] == "p"); nd = len(e) - npf
    # 이벤트 간 시간 = 그 이벤트(라운드/프리필)의 벽시계 비용
    tp = td = 0.0; byb = collections.defaultdict(list); pfb = collections.defaultdict(list)
    for a, b in zip(e, e[1:]):
        dt = b[1] - a[1]
        if b[0] == "p": tp += dt; pfb[b[2]].append(dt)
        else: td += dt; byb[b[2]].append(dt)
    print(f"   프리필 배치 {npf}개 {tp:.3f}s (요청 {sum(x[2] for x in e if x[0]=='p')}개, 토큰 {sum(x[3] for x in e if x[0]=='p')}) | 디코드 라운드 {nd}개 {td:.3f}s")
    print("   프리필 배치 크기별: " + " ".join(f"bs{b}:{len(v)}x{st.mean(v)*1e3:.1f}ms" for b, v in sorted(pfb.items())))
    bins = [(1, 1), (2, 4), (5, 8), (9, 16), (17, 32), (33, 48), (49, 64)]
    print("   배치구간 | 라운드수 | 합계s | 라운드당 ms(중앙) | 평균 커밋/요청")
    for lo, hi in bins:
        v = [d for b, ds in byb.items() if lo <= b <= hi for d in ds]
        cm = [c for x in e if x[0] == "d" and lo <= x[2] <= hi for c in x[3]]
        if v: print(f"   {lo:2d}-{hi:2d} | {len(v):5d} | {sum(v):.3f} | {st.median(v)*1e3:6.2f} | {st.mean(cm):.2f}")
    # 시간대별 배치 크기
    print("   시간(0.25s)별 평균 디코드 배치 / 라운드 수 / 프리필 수:")
    tb = collections.defaultdict(lambda: [0, 0, 0])
    for x in e:
        k = int((x[1] - t0) / 0.25)
        if x[0] == "d": tb[k][0] += x[2]; tb[k][1] += 1
        else: tb[k][2] += x[2]
    print("   " + " ".join(f"[{k*0.25:.2f}s bs{v[0]/max(v[1],1):.0f} r{v[1]} p{v[2]}]" for k, v in sorted(tb.items())))
    for x in e:
        if x[0] == "d":
            for c, sig in zip(x[3], x[4]): allc[sig][c] += 1
print("== 라운드당 커밋 토큰 수 분포 (프롬프트 서명별; 최대 = K+1 =", K + 1, ")")
tot = collections.Counter()
for sig, h in sorted(allc.items(), key=lambda kv: -sum(kv[1].values())):
    n = sum(h.values()); tot.update(h)
    print(f"   sig {sig}: 라운드-요청 {n}, 평균 {sum(k*v for k,v in h.items())/n:.2f}, 최대치({K+1}) 비율 {100*h[K+1]/n:.1f}%, >=K-3 {100*sum(v for k,v in h.items() if k>=K-3)/n:.1f}%, <=4 {100*sum(v for k,v in h.items() if k<=4)/n:.1f}%")
    print("      hist " + " ".join(f"{k}:{v}" for k, v in sorted(h.items())))
n = sum(tot.values())
print(f"   전체: {n}, 평균 {sum(k*v for k,v in tot.items())/n:.2f}, 최대치 비율 {100*tot[K+1]/n:.1f}%")
