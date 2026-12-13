#!/bin/bash
cd "$(dirname "$0")"
python3 e4_system.py rq1 qtune policies export > e4b.log 2>&1
python3 e2_gru.py G0_phase1_gru G2_v2_gru G5_v2_lstm G6_v2_transformer > e2.log 2>&1
python3 e5_coldstart.py > e5.log 2>&1
python3 e6_ensemble.py > e6.log 2>&1
echo ALLDONE >> e6.log
