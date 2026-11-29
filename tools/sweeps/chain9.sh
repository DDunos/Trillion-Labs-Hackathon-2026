#!/bin/bash
cd ~/eng; S="$(cat srv_cmd.txt)"
sleep 3; while pgrep -f "^/bin/bash ./chain8.sh" >/dev/null || pgrep -f "^python3 quick_eng.py" >/dev/null; do sleep 3; done
./qc.sh L1 "CPUS=8 SS_ROUNDLOG=1 SS_MM_VALCACHE=1 LANES=table/text,formula DRAFT_LIST=25,13 $S" 2
./qc.sh L2 "CPUS=8 SS_ROUNDLOG=1 SS_MM_VALCACHE=1 LANES=table/text,formula DRAFT_LIST=33,13 $S" 2
./qc.sh L3 "CPUS=8 SS_ROUNDLOG=1 SS_MM_VALCACHE=1 LANES=table/text,formula DRAFT_LIST=25,9 $S" 2
