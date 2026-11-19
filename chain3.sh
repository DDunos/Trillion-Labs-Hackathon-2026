#!/bin/bash
cd ~/eng
until grep -q "QUICK wall\|실패" out_v0b.txt 2>/dev/null; do sleep 4; done; sleep 4
./qc.sh c5a "CPUS=5 $(cat srv_cmd.txt)" 3
./qc.sh c5b "CPUS=5 SS_MM_VALCACHE=1 SS_PF_ASYNC=1 $(cat srv_cmd.txt)" 3
./qc.sh c5c "CPUS=5 SS_MM_VALCACHE=1 $(cat srv_cmd.txt)" 3
