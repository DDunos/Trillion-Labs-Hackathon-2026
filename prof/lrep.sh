#!/bin/bash
# lrep.sh <tag> : lanes 실험 요약
cd ~/eng; t=$1; grep QUICK out_$t.txt | cut -c1-110
for i in 1 2 3; do f=~/runs/q_$t/output/team_process_$i.log; [ -f $f ] || continue; grep -h "server [01]:\|마지막 완료" $f | tail -5 | cut -c13-140; done
python3 prof/arep.py $t 2>/dev/null | sed -n 4,7p | cut -c1-220
python3 prof/tracks.py ~/runs/q_$t/output/team_process_1.log | grep -A1 "^==" | cut -c1-150
