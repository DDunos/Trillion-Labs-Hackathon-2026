#!/bin/bash
# 사용: ~/exp.sh <실험이름> "<serve 명령>"
# 예:   ~/exp.sh x04 "TOKENIZER_WORKERS=2 python3 serve.py"
set -u
TAG=$1; CMD=$2
OUT=~/runs/$TAG
mkdir -p ~/runs
echo "serve: $CMD" > ~/my-team/team.yaml
echo "=== $TAG : $CMD ==="
( cd ~/my-team && find . -type f -not -path "*/__pycache__/*" | sort )
cd ~/starting_kit
python3 local_run.py --team ../my-team --dev-set ../dev-set --out "$OUT" 2>&1 | tee ~/runs/$TAG.console.log | grep --line-buffered -E "harness|scores:|failed|STOPPED"
echo "--- team log ---"
grep -E "stats|ss-mm|warm-up|failed|built SGLang|starting" "$OUT/output/team_process_1.log" | tail -40
python3 - "$TAG" "$CMD" "$OUT" <<'PY'
import json, sys, time
tag, cmd, out = sys.argv[1:4]
try:
    s = json.load(open(f"{out}/score/scores.json"))
    m = json.load(open(f"{out}/output/metadata.json"))
    row = (f"| {tag} | `{cmd}` | {s['wall_time']} | {' / '.join('%.2f' % w for w in m['wall_times'])} | "
           f"{s['text']} | {s['formula']} | {s['table']} | {s['missing']} | {time.strftime('%H:%M')} |")
except Exception as e:
    row = f"| {tag} | `{cmd}` | 실패: {e} | | | | | | {time.strftime('%H:%M')} |"
open("/home/shadeform/EXPERIMENTS.md", "a").write(row + "\n")
print("--- 기록 ---\n" + row)
PY
