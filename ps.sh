#!/bin/bash
# ps.sh <tag> "<앞에 붙일 스위치>" : 서버 제출 설정 + CPUS=8 + 라운드 로그로 1회 돌리며 스케줄러를 py-spy 로 뜬다
cd ~/eng; TAG=$1
while pgrep -f "^python3 quick_eng.py" >/dev/null || pgrep -f "verify_v.sh" >/dev/null; do sleep 3; done
( sed -e 's#python3 ~/spy_report.py /tmp/spy_$TAG.txt#cp /tmp/spy_$TAG.txt ~/eng/prof/#' ~/spy.sh > /tmp/spy_eng2.sh; bash /tmp/spy_eng2.sh $TAG 7 > prof/spy_$TAG.log 2>&1 ) &
python3 quick_eng.py $TAG "CPUS=8 SS_ROUNDLOG=1 $2 $(cat srv_cmd.txt)" 1 > out_$TAG.txt 2>&1
wait; grep "QUICK\|실패" out_$TAG.txt; python3 prof/spy2.py prof/spy_$TAG.txt -v | cut -c1-170 | head -60
