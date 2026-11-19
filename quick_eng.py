#!/usr/bin/env python3
"""quick.py - 속도만 빨리 재는 실험 러너 (채점과 dev 런을 건너뛴다).

    python3 ~/quick.py <실험이름> "<serve 명령>" [반복수=1]
    예: python3 ~/quick.py x20 "WARMUP=all WARMUP_FLIP=1 python3 serve.py"

주최 측 하네스(programs/ingestion_program/ingestion.py)를 그대로 쓰고 두 가지만 바꾼다.
  - 측정 런 수를 [반복수]로 줄인다 (기본 1). 매 런은 공식과 같이 새 프로세스다.
  - 측정 런이 끝나면 dev 런과 채점을 하지 않고 끝낸다.
같은 이미지, 같은 컨테이너 제한, 같은 시계다. 품질 점수는 나오지 않으므로 채택 후보는 local_run.py(~/exp.sh)로 다시 돌린다.
"""
import json
import os
import shutil
import subprocess
import sys
import time

HOME = os.path.expanduser("~")
KIT = os.path.join(HOME, "starting_kit")
TEAM = os.path.join(HOME, "eng")
DEV = os.path.join(HOME, "dev-set")
IMAGE = "track2-base:v1"
CAP_DROP = ["AUDIT_WRITE", "CHOWN", "DAC_OVERRIDE", "FOWNER", "FSETID", "KILL", "MKNOD", "NET_BIND_SERVICE",
            "NET_RAW", "SETFCAP", "SETPCAP", "SYS_CHROOT"]

ANCHOR = "    # Dev runs in a fresh process that never saw test data."
QUICK_EXIT = '''    if os.environ.get("TRACK2_QUICK") == "1":      # quick.py: dev 런 없이 여기서 끝낸다
        stop_team(proc, logf)
        wall = statistics.median(walls)
        json.dump({"wall_time": wall, "wall_times": walls, "test_runs": runs},
                  open(os.path.join(OUT, "metadata.json"), "w"))
        log(f"QUICK wall time (median of {runs}): {wall:.3f} s  runs={['%.3f' % w for w in walls]}")
        return
'''


def patch_ingestion(path):
    src = open(path).read()
    if ANCHOR not in src:
        sys.exit("ingestion.py 구조가 예상과 다르다 (dev 런 주석을 못 찾음). quick.py 를 쓰지 말고 local_run.py 를 써라.")
    open(path, "w").write(src.replace(ANCHOR, QUICK_EXIT + ANCHOR, 1))


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    tag, cmd = sys.argv[1], sys.argv[2]
    runs = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    work = os.path.join(HOME, "runs", "q_" + tag)
    if os.path.exists(work):       # 이전 결과는 root 소유일 수 있어 컨테이너로 지운다
        subprocess.run(["docker", "run", "--rm", "-v", f"{os.path.dirname(work)}:/w", "--entrypoint", "rm", IMAGE,
                        "-rf", f"/w/{os.path.basename(work)}"], check=True, capture_output=True)
    os.makedirs(work)

    open(os.path.join(TEAM, "team.yaml"), "w").write(f"serve: {cmd}\n")
    files = sorted(os.path.relpath(os.path.join(r, f), TEAM) for r, _, fs in os.walk(TEAM) for f in fs
                   if "__pycache__" not in r and ".git" not in r.split(os.sep))
    print(f"=== {tag} : {cmd}  (runs={runs}) ===\n제출 폴더: {files}", flush=True)

    shutil.copytree(os.path.join(KIT, "programs", "ingestion_program"), os.path.join(work, "program"))
    patch_ingestion(os.path.join(work, "program", "ingestion.py"))
    cfg_p = os.path.join(work, "program", "timing.json")
    cfg = json.load(open(cfg_p))
    cfg["test_runs"] = runs
    json.dump(cfg, open(cfg_p, "w"))
    shutil.copytree(TEAM, os.path.join(work, "team"), ignore_dangling_symlinks=True,
                    ignore=shutil.ignore_patterns("__pycache__", ".git"))
    os.makedirs(os.path.join(work, "output"))
    for split in ("test", "dev"):
        d = os.path.join(work, "input_data", split)
        shutil.copytree(os.path.join(DEV, "images"), os.path.join(d, "images"))
        shutil.copy(os.path.join(DEV, "manifest.jsonl"), os.path.join(d, "manifest.jsonl"))

    subprocess.run(["docker", "run", "--rm", "-v", f"{work}:/w", IMAGE, "chown", "-R", "0:0", "/w"],
                   check=True, capture_output=True)
    t0 = time.time()
    ing = subprocess.run(
        ["docker", "run", "--rm", "--network", "none", "--security-opt", "no-new-privileges", "--shm-size=16g",
         "--device", "nvidia.com/gpu=all", *[x for c in CAP_DROP for x in ("--cap-drop", c)],
         "-e", "TRACK2_QUICK=1",
         "-v", f"{work}/program:/app/program", "-v", f"{work}/team:/app/ingested_program:ro",
         "-v", f"{work}/input_data:/app/input_data", "-v", f"{work}/output:/app/output",
         "-w", "/app/program", IMAGE, "python3", "ingestion.py"])
    subprocess.run(["docker", "run", "--rm", "-v", f"{work}:/w", "--entrypoint", "sh", IMAGE, "-c",
                    f"chown -R {os.getuid()}:{os.getgid()} /w && chmod -R u+rwX /w"], check=True, capture_output=True)
    took = time.time() - t0

    log = os.path.join(work, "output", "team_process_1.log")
    if os.path.exists(log):
        keys = ("[stats]", "[ss-mm]", "warm-up", "failed", "built SGLang", "starting ", "ss-vit-graph", "Traceback", "Error")
        lines = [l.rstrip() for l in open(log, errors="replace") if any(k in l for k in keys)]
        print("--- team log ---")
        print("\n".join(lines[-45:]))
    try:
        m = json.load(open(os.path.join(work, "output", "metadata.json")))
        walls = " / ".join("%.2f" % w for w in m["wall_times"])
        row = f"| {tag} (quick) | `{cmd}` | {m['wall_time']:.3f} | {walls} | - | - | - | - | {time.strftime('%H:%M')} |"
    except Exception as e:
        row = f"| {tag} (quick) | `{cmd}` | 실패 (exit {ing.returncode}): {e} | | | | | | {time.strftime('%H:%M')} |"
    open(os.path.join(HOME, "eng", "EXPERIMENTS_eng.md"), "a").write(row + "\n")
    print(f"--- 기록 ({took:.0f}초 소요) ---\n{row}\n로그: {work}/output/")


if __name__ == "__main__":
    main()
