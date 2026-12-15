#!/bin/bash
R=/data/qbao775/sadl_verify; cd $R/SADL
ev(){ # run tag bank goalmode
  O=$R/ctrl/$1_direct_$2.json; [ -f $O ] && return
  SADL_EVAL_BG=$3 SADL_EVAL_BG_GOAL=$4 SADL_EVAL_BG_DUMP=$R/ctrl/dump_$2.npz timeout 3000 ../.venv/bin/python evaluate.py --gpu 6 --checkpoint $R/runs/$1/exports/tworoom --task tworoom \
    --data-dir ../hf/datasets --planner direct --seeds 0 1 --episodes 50 --output $O 2>&1 | tail -1 | sed "s/^/$1 $2: /"; }
T=$R/indep/bg_bank_test.pt
for s in 3072 3073 3074; do
  until [ -f $R/runs/EXPI_S$s/COMPLETE.json ]; do pgrep -f "run_exp.sh 5,6 EXPI" >/dev/null || { echo "training stopped before EXPI_S$s"; exit 1; }; sleep 20; done; sleep 5
  ev EXPI_S$s bg $T same; ev EXPI_S$s bgdiff $T different; ev EXPI_S$s white "" same
  CUDA_VISIBLE_DEVICES=6 ../.venv/bin/python ../indep/probe.py $R/runs/EXPI_S$s 2>/dev/null | tail -1 | tee -a $R/indep/probe_i.jsonl
done
for s in 3072 3073 3074; do ev EXPG_S$s white "" same; ev EXPF_S$s bgdiff $T different; done
echo CTRL_DONE
