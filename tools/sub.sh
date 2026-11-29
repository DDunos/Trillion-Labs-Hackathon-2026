#!/bin/bash
# sub.sh <tag> "<추가 스위치>" : 정해진 serve 줄 + 추가 스위치로 ~/eng 에서 zip 을 만들어 제출한다 (h.sh 의 mks 와 같은 방식, 원본만 ~/eng).
# 시간당 5회 한도는 SUBMIT_LOG.md 의 최근 1시간 줄 수로 확인한다. 측정 전용 스위치가 있으면 거부한다.
set -u
TAG=$1; EXTRA=${2:-}
BASE='WARMUP=all WARMUP_FLIP=1 SS_GLM_VIT_SDPA=1 TOKENIZER_WORKERS=1 SS_MM_DEVICE=cpu CONCURRENCY=402 SGLANG_MM_SKIP_COMPUTE_HASH=1 SS_MM_MAXPIX_TEXT=80000 SS_MM_MAXPIX_FORMULA=80000 SS_MM_MAXPIX_TABLE=401408 DRAFT=25 SS_HEAD_IDS=1 ORDER=long MAXTOK_TEXT=1024 MAXTOK_FORMULA=768 MAXTOK_TABLE=1536 MPS=1 N_SERVERS=2 MAXREQ=64 python3 serve.py'
CMD="${EXTRA:+$EXTRA }$BASE"
for bad in CPUS= CPUSLOW SS_ROUNDLOG SS_SCHED_PROF SELFSPEC_TIME SS_ABL_ SS_HEAD_BENCH SS_GLM_VIT_TIME SELFSPEC_CHECK SELFSPEC_SHADOW SS_SEED_LSE_CHECK; do
  case "$CMD" in *"$bad"*) echo "거부: 측정 전용 스위치 $bad"; exit 2;; esac
done
now=$(date +%s); n=$(awk -F'|' -v now=$now '$2+0 > now-3600 {c++} END {print c+0}' ~/eng/sub/.times 2>/dev/null)
[ "${n:-0}" -ge 5 ] && { echo "거부: 최근 1시간 제출 $n 회 (한도 5)"; exit 3; }
d=$(mktemp -d); cp -r ~/eng/. "$d/"; rm -rf "$d/sub" "$d/prof" "$d/shelved" "$d"/out_*.txt "$d"/*.out "$d"/*.zip "$d/.git"
echo "serve: $CMD" > "$d/team.yaml"
Z=~/eng/sub/$TAG.zip
(cd "$d" && rm -f $Z && zip -qr $Z . -x "__pycache__/*" "*/__pycache__/*" ".git/*" ".gitignore"); rm -rf "$d"
unzip -l $Z | tail -1
L=~/eng/sub/$TAG.submit.log
(cd ~/starting_kit; i=0; until timeout 300 python3 submit.py $Z < /dev/null 2>&1 | tee $L | grep -q "Submitted"; do grep -q "already has 2" $L || { tail -5 $L; break; }; i=$((i+1)); [ $i -gt 60 ] && break; sleep 20; done; tail -1 $L)
if grep -q "Submitted" $L; then
  id=$(grep -o "submission [0-9]*" $L | grep -o "[0-9]*" | tail -1)
  echo "|$now|" >> ~/eng/sub/.times
  echo "| $(TZ=Asia/Seoul date +%H:%M) | $TAG | $id | ${EXTRA:-(없음: 현재 최고 설정 반복)} | LOCAL | 대기 | 대기 | 대기 |" >> ~/eng/SUBMIT_LOG.md
fi
