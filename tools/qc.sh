#!/bin/bash
# qc.sh <tag> "<serve 명령 전체>" [runs=2] : 명령 전체를 주고 quick_eng 를 돌린다
cd ~/eng; python3 quick_eng.py "$1" "$2" "${3:-2}" > out_$1.txt 2>&1; grep "QUICK\|실패" out_$1.txt
