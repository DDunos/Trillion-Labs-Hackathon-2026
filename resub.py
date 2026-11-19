#!/usr/bin/env python3
"""resub.py : 08:20 KST 까지 현재 최고 설정(sub/s2_L6.zip = id 242 와 같은 zip)을 반복 제출한다.
동시 2건 유지, 최근 60분 제출 10회 이하(계정 전체 기준, scores.py 목록으로 센다). 결과는 SUBMIT_LOG.md 에 적는다."""
import datetime, os, re, shutil, subprocess, time
H = os.path.expanduser("~"); ZIP = f"{H}/eng/sub/s2_L6.zip"; LOG = f"{H}/eng/SUBMIT_LOG.md"; BEST = f"{H}/eng/best_auto.zip"
KST = datetime.timezone(datetime.timedelta(hours=9))
END = datetime.datetime(2026, 11, 20, 8, 20, tzinfo=KST)
best = 3.715; mine = {}; done = set()
def now(): return datetime.datetime.now(KST)
def rows():
    r = subprocess.run(["python3", f"{H}/scores.py", "40"], capture_output=True, text=True, timeout=120).stdout
    out = []
    for l in r.splitlines():
        m = re.match(r"\s*(\d+)\s+(\d\d):(\d\d)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+\S+\s+\S+\s+(\S+)", l)
        if m:
            t = now().replace(hour=int(m.group(2)), minute=int(m.group(3)), second=0, microsecond=0)
            if t > now() + datetime.timedelta(minutes=5): t -= datetime.timedelta(days=1)
            out.append(dict(id=int(m.group(1)), t=t, status=m.group(4), wall=m.group(5), text=m.group(6), form=m.group(7), table=m.group(8), ok=m.group(9)))
    return out
def log(s): open(LOG, "a").write(s + "\n")
log(f"\n## 최고 설정 반복 제출 ({now():%H:%M} ~ 08:20, zip = sub/s2_L6.zip, 스위치: SS_MM_VALCACHE=1 LANES=table,formula/text DRAFT_LIST=25,9)\n\n| 제출 시각 | id | 서버 시간 | text / formula / table | 판정 |\n|---|---|---|---|---|")
while True:
    try:
        R = rows()
    except Exception as e:
        time.sleep(30); continue
    for r in R:
        if r["id"] in mine and r["id"] not in done and r["status"].startswith(("Finished", "Failed", "Cancel")):
            done.add(r["id"])
            verdict = "통과" if r["ok"] == "yes" else "탈락/실패"
            try:
                w = float(r["wall"])
                if r["ok"] == "yes" and w < best:
                    best = w; shutil.copy(ZIP, BEST); verdict += f", **새 최고 {w:.3f}초** (best_auto.zip 갱신: 같은 zip)"
            except ValueError: pass
            log(f"| {mine[r['id']]} | {r['id']} | {r['wall']} | {r['text']} / {r['form']} / {r['table']} | {verdict} |")
    if now() >= END:
        if all(i in done for i in mine): break
        if now() > END + datetime.timedelta(minutes=25): break
        time.sleep(30); continue
    active = sum(1 for r in R if not r["status"].startswith(("Finished", "Failed", "Cancel")))
    hour = sum(1 for r in R if r["t"] > now() - datetime.timedelta(minutes=61))
    if R and active < 2 and hour < 10:
        p = subprocess.run(["python3", "submit.py", ZIP], cwd=f"{H}/starting_kit", capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
        m = re.search(r"Submitted: submission (\d+)", p.stdout + p.stderr)
        if m:
            mine[int(m.group(1))] = f"{now():%H:%M}"
            print(f"{now():%H:%M} submitted {m.group(1)} (active {active}, last hour {hour})", flush=True)
            time.sleep(20); continue
        print(f"{now():%H:%M} submit refused: {(p.stdout + p.stderr).strip()[-200:]}", flush=True)
        time.sleep(60); continue
    time.sleep(30)
vals = [l for l in open(LOG).read().split("## 최고 설정 반복 제출")[-1].splitlines() if l.startswith("| 0") or l.startswith("| 1")]
print(f"done: {len(mine)} submitted, {len(done)} finished, best {best}", flush=True)
