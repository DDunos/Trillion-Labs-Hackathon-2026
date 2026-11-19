#!/bin/bash
cd ~/eng; S="$(cat srv_cmd.txt)"; B="$(cat base_cmd.txt)"
while pgrep -f "^python3 quick_eng.py" >/dev/null; do sleep 3; done
./qc.sh v0 "CPUS=8 $S" 3
./qc.sh v1 "CPUS=8 SS_MM_VALCACHE=1 $S" 3
./qc.sh v2 "$S" 3
./qc.sh v3 "SS_MM_VALCACHE=1 $S" 3
./qc.sh e06 "SS_MM_VALCACHE=1 $B" 3
