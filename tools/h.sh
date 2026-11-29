mkw() { echo "serve: $2" > ~/my-team/team.yaml; cd ~/my-team && rm -f ../$1.zip && zip -qr ../$1.zip . -x "__pycache__/*" "*/__pycache__/*" ".git/*" ".gitignore"; cd ~/starting_kit; until python3 submit.py ../$1.zip 2>&1 | tee /tmp/sub.log | grep -q "Submitted"; do grep -q "already has 2" /tmp/sub.log || { cat /tmp/sub.log; break; }; sleep 20; done; tail -1 /tmp/sub.log; }
cap() { echo "SS_MM_MAXPIX_TEXT=$1 SS_MM_MAXPIX_FORMULA=$2 SS_MM_MAXPIX_TABLE=$3"; }
H="WARMUP=all WARMUP_FLIP=1 SS_GLM_VIT_SDPA=1 TOKENIZER_WORKERS=4 SS_MM_DEVICE=cpu MAXREQ=96 CONCURRENCY=402 SGLANG_MM_SKIP_COMPUTE_HASH=1"
alias sc='python3 ~/scores.py 6'
C="$(cap 80000 200000 401408)"
B="$H $C"
B1="${H/TOKENIZER_WORKERS=4/TOKENIZER_WORKERS=1} $C"
B2="${H/TOKENIZER_WORKERS=4/TOKENIZER_WORKERS=2} $C"
H1="${H/TOKENIZER_WORKERS=4/TOKENIZER_WORKERS=1}"
M="MPS=1 N_SERVERS=2 MAXREQ=64 python3 serve.py"
mks() { local d; d=$(mktemp -d); cp -r ~/my-team/. "$d/"; echo "serve: $2" > "$d/team.yaml"; (cd "$d" && rm -f ~/$1.zip && zip -qr ~/$1.zip . -x "__pycache__/*" "*/__pycache__/*" ".git/*" ".gitignore"); rm -rf "$d"; (cd ~/starting_kit; until python3 submit.py ~/$1.zip 2>&1 | tee /tmp/sub_$1.log | grep -q "Submitted"; do grep -q "already has 2" /tmp/sub_$1.log || { cat /tmp/sub_$1.log; break; }; sleep 20; done; tail -1 /tmp/sub_$1.log); }
T="MAXTOK_TEXT=1024 MAXTOK_FORMULA=768 MAXTOK_TABLE=2048"
LN="LANES=table;text,formula ORDER=size MPS=1 N_SERVERS=2"
LN="LANES=table;text,formula ORDER=size MPS=1 N_SERVERS=2"
LN="LANES=table/text,formula ORDER=size MPS=1 N_SERVERS=2"
mks2() { local d; d=$(mktemp -d); cp -r ~/my-team/. "$d/"; (cd "$d" && python3 -m zipfile -e ~/$3 .); echo "serve: $2" > "$d/team.yaml"; (cd "$d" && rm -f ~/$1.zip && zip -qr ~/$1.zip . -x "__pycache__/*" "*/__pycache__/*" ".git/*" ".gitignore"); rm -rf "$d"; (cd ~/starting_kit; until python3 submit.py ~/$1.zip 2>&1 | tee /tmp/sub_$1.log | grep -q "Submitted"; do grep -q "already has 2" /tmp/sub_$1.log || { cat /tmp/sub_$1.log; break; }; sleep 20; done; tail -1 /tmp/sub_$1.log); }
