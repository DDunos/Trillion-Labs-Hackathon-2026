#!/bin/bash
# ar.sh <tag> "<앞에 붙일 스위치>" [runs=1] [spy=1] : 서버 제출 설정 + CPUS=8 + SS_SCHED_PROF=1 로 도착 곡선을 잰다
cd ~/eng
S='WARMUP=all WARMUP_FLIP=1 SS_GLM_VIT_SDPA=1 TOKENIZER_WORKERS=1 SS_MM_DEVICE=cpu MAXREQ=96 CONCURRENCY=402 SGLANG_MM_SKIP_COMPUTE_HASH=1 SS_MM_MAXPIX_TEXT=80000 SS_MM_MAXPIX_FORMULA=80000 SS_MM_MAXPIX_TABLE=401408 DRAFT=25 SS_HEAD_IDS=1 ORDER=long MAXTOK_TEXT=1024 MAXTOK_FORMULA=768 MAXTOK_TABLE=1536 MPS=1 N_SERVERS=2 MAXREQ=64 python3 serve.py'
while pgrep -f "^python3 quick_eng.py" >/dev/null; do sleep 3; done
[ "${4:-1}" = 1 ] && (bash prof/spy_fe.sh $1 6 &)
python3 quick_eng.py $1 "CPUS=8 SS_SCHED_PROF=1 $2 $S" ${3:-1} > out_$1.txt 2>&1
grep "QUICK\|실패" out_$1.txt
for i in 1 2 3; do f=~/runs/q_$1/output/team_process_$i.log; [ -f $f ] || continue; echo "-- run $i 도착 곡선(측정 구간) / 전처리 통계"; grep "ss-arr\|ss-mm\] n=" $f | tail -12 | cut -c1-200; grep "완료 시점\|server [01]:" $f | tail -3 | cut -c1-140; done
