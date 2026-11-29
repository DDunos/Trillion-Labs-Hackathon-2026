#!/usr/bin/env python3
"""score_quick.py <tag> [run=1] : quick 실행의 예측을 주최 측 채점기로 채점한다 (GPU 를 쓰지 않는다).
dev 예측 자리에는 같은 실행의 test 예측을 넣는다(로컬에서는 두 split 이 같은 dev 세트다)."""
import json, os, shutil, subprocess, sys, tempfile
tag, run = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "1")
H = os.path.expanduser("~"); src = f"{H}/runs/q_{tag}/output"
w = tempfile.mkdtemp(prefix="sq_", dir=f"{H}/eng/prof")
for d in ("output", "score", "reference_data"): os.makedirs(f"{w}/{d}")
shutil.copytree(f"{H}/starting_kit/programs/scoring_program", f"{w}/scoring_program")
shutil.copy(f"{src}/predictions_test_{run}.jsonl", f"{w}/output/predictions_test_1.jsonl")
shutil.copy(f"{src}/predictions_test_{run}.jsonl", f"{w}/output/predictions_dev.jsonl")
m = json.load(open(f"{src}/metadata.json")); m["wall_times"] = [m["wall_times"][int(run) - 1]]; m["test_runs"] = 1
m["wall_time"] = m["wall_times"][0]
json.dump(m, open(f"{w}/output/metadata.json", "w"))
tg = [json.loads(l) for l in open(f"{H}/dev-set/targets.jsonl") if l.strip()]
with open(f"{w}/reference_data/reference.jsonl", "w") as o:
    for sp in ("test", "dev"):
        for t in tg: o.write(json.dumps({**t, "split": sp}, ensure_ascii=False) + "\n")
r = subprocess.run(["docker", "run", "--rm", "--network", "none", "-v", f"{w}/scoring_program:/app/program",
                    "-v", f"{w}/reference_data:/app/input/ref:ro", "-v", f"{w}/output:/app/input/res:ro",
                    "-v", f"{w}/score:/app/output", "-w", "/app/program", "track2-base:v1", "python3", "scoring.py"],
                   capture_output=True, text=True)
subprocess.run(["docker", "run", "--rm", "-v", f"{w}:/w", "--entrypoint", "sh", "track2-base:v1", "-c",
                f"chown -R {os.getuid()}:{os.getgid()} /w && chmod -R u+rwX /w"], capture_output=True)
try:
    s = json.load(open(f"{w}/score/scores.json"))
    print(f"{tag}:{run} text={s['text']} formula={s['formula']} table={s['table']} quality={s['quality']} missing={s['missing']}")
except Exception as e:
    print("채점 실패", e, r.stdout[-800:], r.stderr[-800:])
shutil.rmtree(w, ignore_errors=True)
