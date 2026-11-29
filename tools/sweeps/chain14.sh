#!/bin/bash
cd ~/eng; S="$(cat srv_cmd.txt)"; P="CPUS=8 SS_MM_VALCACHE=1"
./qc.sh A29b "$P LANES=table,formula/text DRAFT_LIST=29,9 $S" 2
./qc.sh L6c "$P LANES=table,formula/text DRAFT_LIST=25,9 $S" 2
