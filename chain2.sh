#!/bin/bash
cd ~/eng
until grep -q "QUICK wall\|실패" out_x1.txt 2>/dev/null; do sleep 4; done; sleep 4
./qc.sh n0 "CPUS=8 SS_ABL_NOSEED=1 $(cat srv_cmd.txt)" 3
./qc.sh v0b "CPUS=8 $(cat srv_cmd.txt)" 3
