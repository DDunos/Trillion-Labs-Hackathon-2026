#!/bin/bash
# q.sh <tag> "<앞에 붙일 스위치>" [runs=3] [spy초=0]  : 기준 설정 앞에 스위치를 붙여 quick_eng 를 돌린다
TAG=$1; PRE=$2; RUNS=${3:-3}; SPY=${4:-0}
cd ~/eng
CMD="$PRE $(cat base_cmd.txt)"; CMD="${CMD# }"
if [ "$SPY" != 0 ]; then ( sed -e 's#~/spy_report.py#~/spy_report.py /tmp/spy_$TAG.txt; cp /tmp/spy_$TAG.txt ~/eng/prof/; true#' ~/spy.sh > /tmp/spy_eng.sh; mkdir -p ~/eng/prof; bash /tmp/spy_eng.sh $TAG $SPY > ~/eng/prof/spy_$TAG.report 2>&1 ) & fi
python3 quick_eng.py $TAG "$CMD" $RUNS > out_$TAG.txt 2>&1
wait
grep "wall time" out_$TAG.txt
