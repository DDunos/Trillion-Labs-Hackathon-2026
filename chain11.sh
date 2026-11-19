#!/bin/bash
cd ~/eng; S="$(cat srv_cmd.txt)"
sleep 3; while pgrep -f "^/bin/bash ./chain10.sh" >/dev/null || pgrep -f "^python3 quick_eng.py" >/dev/null; do sleep 3; done
./qc.sh L4c "CPUS=8 SS_MM_VALCACHE=1 LANES=table,formula/text DRAFT_LIST=25,13 $S" 3
./qc.sh L7 "CPUS=8 SS_ROUNDLOG=1 SS_MM_VALCACHE=1 LANES=table,formula/text DRAFT_LIST=33,13 $S" 2
./qc.sh L4n "SS_MM_VALCACHE=1 LANES=table,formula/text DRAFT_LIST=25,13 $S" 3
./qc.sh v3 "SS_MM_VALCACHE=1 $S" 3
