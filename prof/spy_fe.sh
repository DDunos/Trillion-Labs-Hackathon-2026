#!/bin/bash
# spy_fe.sh <tag> [초=6] : 측정 구간 동안 HTTP+전처리(토크나이저 매니저) 프로세스를 py-spy 로 뜬다
TAG=$1; DUR=${2:-6}; LOG=~/runs/q_$TAG/output/team_process_1.log; PY=~/.local/bin/py-spy
for i in $(seq 1200); do PID=$(pgrep -f "sglang.launch_server" | head -1); [ -n "${PID:-}" ] && break; sleep 0.5; done
for i in $(seq 3000); do sudo grep -q "warm-up(flip" "$LOG" 2>/dev/null && break; sleep 0.1; done
sudo "$PY" record --pid "$PID" -d "$DUR" -r 200 -f raw -o /tmp/spyfe_$TAG.txt >/dev/null 2>&1
sudo cp /tmp/spyfe_$TAG.txt ~/eng/prof/; sudo chown $(id -u) ~/eng/prof/spyfe_$TAG.txt
