#!/bin/bash
cd ~/eng; S="$(cat srv_cmd.txt)"
./qc.sh L4 "CPUS=8 SS_ROUNDLOG=1 SS_MM_VALCACHE=1 LANES=table,formula/text DRAFT_LIST=25,13 $S" 2
./qc.sh L5 "CPUS=8 SS_ROUNDLOG=1 SS_MM_VALCACHE=1 LANES=table,text/text,formula DRAFT_LIST=25,13 $S" 2
./qc.sh L6 "CPUS=8 SS_ROUNDLOG=1 SS_MM_VALCACHE=1 LANES=table,formula/text DRAFT_LIST=25,9 $S" 2
