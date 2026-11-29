#!/usr/bin/env python3
"""내 제출의 과제별 점수까지 전부 보여준다. 사용: python3 ~/scores.py [개수=12]"""
import datetime, os, sys
sys.path.insert(0, os.path.expanduser("~/starting_kit"))
import submit as S

LINES = {"text": 96.24, "formula": 94.88, "table": 97.5}
n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
site = S.SITE.rstrip("/")
token = S.get_token(site, False)
me = S.api(site, "GET", "my_profile/", token=token).get("username")
comp = S.api(site, "GET", f"competitions/{S.COMPETITION}/", token=token)
phase = sorted(comp["phases"], key=lambda p: p["index"])[0]
rows = S.api(site, "GET", f"submissions/?phase={phase['id']}&page_size=100", token=token)
rows = [r for r in (rows.get("results", rows) if isinstance(rows, dict) else rows) if r.get("owner") == me]
kst = datetime.timezone(datetime.timedelta(hours=9))
f = lambda sc, k, p=2: f"{sc[k]:.{p}f}" if k in sc else "-"
print(f"{'id':>4} {'시각':5} {'상태':9} {'wall':>6} {'text':>6} {'form':>6} {'table':>6} {'total':>6} {'dev':>6} 통과  여유(text/form/table)")
for r in sorted(rows, key=lambda r: r["id"], reverse=True)[:n]:
    sc = {x["column_key"]: float(x["score"]) for x in r.get("scores") or []}
    when = datetime.datetime.fromisoformat(r["created_when"].replace("Z", "+00:00")).astimezone(kst)
    ok = {1.0: "yes", 0.0: "NO"}.get(sc.get("eligible"), "-")
    margin = " / ".join(f"{sc[k] - v:+.2f}" if k in sc else "-" for k, v in LINES.items())
    print(f"{r['id']:>4} {when:%H:%M} {r['status'][:9]:9} {f(sc,'wall_time',3):>6} {f(sc,'text'):>6} {f(sc,'formula'):>6} "
          f"{f(sc,'table'):>6} {f(sc,'quality'):>6} {f(sc,'dev'):>6} {ok:4} {margin}")
print("통과선: text 96.24 / formula 94.88 / table 97.5.  과제별 점수는 3회 중 최저값.")
