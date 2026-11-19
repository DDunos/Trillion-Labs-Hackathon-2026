#!/bin/bash
cd ~/eng; S="$(cat srv_cmd.txt)"
./qc.sh s40a "CPUS=8 CPUSLOW=0.4 $S" 3
./qc.sh s40b "CPUS=8 CPUSLOW=0.4 SS_MM_VALCACHE=1 $S" 3
./qc.sh s40c "CPUS=8 CPUSLOW=0.4 SS_MM_VALCACHE=1 SS_PF_ASYNC=1 $S" 3
./qc.sh s40d "CPUS=8 CPUSLOW=0.4 SS_MM_VALCACHE=1 SS_CLIENT_PRESCALE=3 $S" 3
