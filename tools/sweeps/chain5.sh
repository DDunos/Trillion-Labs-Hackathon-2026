#!/bin/bash
cd ~/eng; S="$(cat srv_cmd.txt)"
sleep 30; while pgrep -f "^/bin/bash ./chain4.sh" >/dev/null || pgrep -f "^python3 quick_eng.py" >/dev/null; do sleep 3; done
./qc.sh o1 "CPUS=8 SS_ROUNDLOG=1 SS_MM_VALCACHE=1 ORDER2=px $S" 3
./qc.sh o0 "CPUS=8 SS_ROUNDLOG=1 SS_MM_VALCACHE=1 $S" 3
./qc.sh o2 "CPUS=8 SS_ROUNDLOG=1 SS_MM_VALCACHE=1 ORDER2=bytes $S" 3
