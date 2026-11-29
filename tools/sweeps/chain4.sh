#!/bin/bash
cd ~/eng; S="$(cat srv_cmd.txt)"
while pgrep -f "^python3 quick_eng.py" >/dev/null; do sleep 3; done
./qc.sh s50a "CPUS=8 CPUSLOW=0.5 $S" 3
./qc.sh s50b "CPUS=8 CPUSLOW=0.5 SS_MM_VALCACHE=1 $S" 3
