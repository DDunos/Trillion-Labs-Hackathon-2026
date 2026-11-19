#!/usr/bin/env python3
"""tracks.py <log> : [rl] 로그에서 요청별 궤적(첫 라운드 시각, 마지막 라운드 시각, 라운드 수, 출력 토큰)을 복원해 늦게 끝난 요청을 보여 준다."""
import sys, collections
ev = collections.defaultdict(list)
for l in open(sys.argv[1], errors="replace"):
    p = l.split()
    try:
        if l.startswith("[rl] ") and len(p) == 7:
            ev[p[1]].append(("d", float(p[2]), [int(x) for x in p[4].split(",")], p[5].split(","), [int(x) for x in p[6].split(",")]))
        elif l.startswith("[rl-p] ") and len(p) == 5: ev[p[1]].append(("p", float(p[2])))
    except Exception: pass
NAME = {"290": "table", "975": "text", "388": "formula"}
for pid, e in sorted(ev.items()):
    s = 0; lastp = None
    for k in range(len(e)):
        if e[k][0] == "p":
            if lastp is not None and e[k][1] - lastp > 1.0: s = k
            lastp = e[k][1]
    e = e[s:]; t0 = e[0][1]
    act = collections.defaultdict(list)   # (sig, len) -> [track]
    done = []
    nround = 0
    for x in e:
        if x[0] != "d": continue
        nround += 1
        new = collections.defaultdict(list)
        for c, sig, L in zip(x[2], x[3], x[4]):
            k = (sig, L - c)
            if act[k]: tr = act[k].pop()
            else: tr = {"sig": sig, "t_in": x[1] - t0, "rounds": 0, "r_in": nround}
            tr["rounds"] += 1; tr["t_last"] = x[1] - t0; tr["len"] = L
            new[(sig, L)].append(tr)
        for k, v in act.items(): done += v
        act = new
    for v in act.values(): done += v
    done.sort(key=lambda t: -t["t_last"])
    print(f"== srv {pid}: 라운드 {nround}, 요청 궤적 {len(done)}개. 늦게 끝난 10개:")
    for t in done[:10]:
        print(f"   {NAME.get(t['sig'], t['sig']):8s} 첫 라운드 {t['t_in']:.2f}s(#{t['r_in']}) 끝 {t['t_last']:.2f}s 라운드 {t['rounds']:3d} 토큰 {t['len']:4d} ({t['len']/t['rounds']:.1f}/라운드)")
    many = sorted(done, key=lambda t: -t["rounds"])[:6]
    print("   라운드가 가장 많은 6개: " + " | ".join(f"{NAME.get(t['sig'], t['sig'])} {t['rounds']}R {t['len']}tok in@{t['t_in']:.2f} out@{t['t_last']:.2f}" for t in many))
