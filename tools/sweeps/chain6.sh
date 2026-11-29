#!/bin/bash
cd ~/eng; S="$(cat srv_cmd.txt)"
./qc.sh o1 "CPUS=8 SS_ROUNDLOG=1 SS_MM_VALCACHE=1 ORDER2=px $S" 3
./qc.sh o0 "CPUS=8 SS_ROUNDLOG=1 SS_MM_VALCACHE=1 $S" 3
./qc.sh s50a "CPUS=8 CPUSLOW=0.4 $S" 2
./qc.sh s50b "CPUS=8 CPUSLOW=0.4 SS_MM_VALCACHE=1 $S" 2
./qc.sh o2 "CPUS=8 SS_ROUNDLOG=1 SS_MM_VALCACHE=1 ORDER2=bytes $S" 3
