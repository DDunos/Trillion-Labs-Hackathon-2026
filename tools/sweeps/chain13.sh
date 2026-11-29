#!/bin/bash
cd ~/eng; S="$(cat srv_cmd.txt)"; P="CPUS=8 SS_MM_VALCACHE=1"
./qc.sh T5 "$P LANES=table,formula/text DRAFT_LIST=25,5 $S" 2
./qc.sh F1 "$P LANES=table,formula/text,formula DRAFT_LIST=25,7 $S" 2
S3="${S/N_SERVERS=2 MAXREQ=64/N_SERVERS=3 MAXREQ=64}"
./qc.sh X3 "$P LANES=table/formula/text DRAFT_LIST=25,13,9 SRV_TOKENS_LIST=90000,40000,40000 SRV_MEMFRAC=0.95 $S3" 2
./qc.sh A29 "$P LANES=table,formula/text DRAFT_LIST=29,7 $S" 2
./qc.sh A23 "$P LANES=table,formula/text DRAFT_LIST=23,7 $S" 2
