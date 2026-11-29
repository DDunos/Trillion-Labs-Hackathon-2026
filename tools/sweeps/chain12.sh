#!/bin/bash
cd ~/eng; S="$(cat srv_cmd.txt)"; P="CPUS=8 SS_MM_VALCACHE=1 LANES=table,formula/text"
./qc.sh M1 "$P DRAFT_LIST=25,9 MAXREQ_LIST=32,64 $S" 2
./qc.sh M2 "$P DRAFT_LIST=25,9 ORDER2=px $S" 2
./qc.sh T7 "$P DRAFT_LIST=25,7 $S" 2
./qc.sh A21 "$P DRAFT_LIST=21,9 $S" 2
./qc.sh A29 "$P DRAFT_LIST=29,9 $S" 2
./qc.sh T11 "$P DRAFT_LIST=25,11 $S" 2
./qc.sh M3 "$P DRAFT_LIST=25,9 ORDER2=px MAXREQ_LIST=32,64 $S" 2
