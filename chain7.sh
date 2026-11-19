#!/bin/bash
cd ~/eng; S="$(cat srv_cmd.txt)"
sleep 5; while pgrep -f "^python3 quick_eng.py" >/dev/null; do sleep 3; done
./qc.sh og1 "CPUS=8 SS_ROUNDLOG=1 SS_MM_VALCACHE=1 ORDER2=px SS_PREFILL_MIN=12 SS_PREFILL_MAXSKIP=3 $S" 3
./qc.sh og2 "CPUS=8 SS_ROUNDLOG=1 SS_MM_VALCACHE=1 SS_PREFILL_MIN=12 SS_PREFILL_MAXSKIP=3 $S" 3
./qc.sh s50a "CPUS=8 CPUSLOW=0.4 $S" 2
./qc.sh s50b "CPUS=8 CPUSLOW=0.4 SS_MM_VALCACHE=1 $S" 2
