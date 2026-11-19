#!/bin/bash
cd ~/eng
until grep -q "QUICK wall\|실패" out_ar1.txt 2>/dev/null; do sleep 4; done; sleep 5
./ar.sh ar3 "SS_MM_VALCACHE=1" 2 0 > ar3.out 2>&1
./ar.sh ar2 "SS_CLIENT_PRESCALE=3" 2 0 > ar2.out 2>&1
./ar.sh ar4 "SS_MM_VALCACHE=1 SS_CLIENT_PRESCALE=3" 2 1 > ar4.out 2>&1
