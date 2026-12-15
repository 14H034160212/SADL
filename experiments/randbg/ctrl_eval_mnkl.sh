#!/bin/bash
R=/data/qbao775/sadl_verify; cd $R/SADL
ev(){ # run tag bank goalmode
  O=$R/ctrl/$1_direct_$2.json; [ -f $O ] && return
  SADL_EVAL_BG=$3 SADL_EVAL_BG_GOAL=$4 SADL_EVAL_BG_DUMP=$R/ctrl/dump_$2.npz timeout 3000 ../.venv/bin/python evaluate.py --gpu 3 --checkpoint $R/runs/$1/exports/tworoom --task tworoom \
    --data-dir ../hf/datasets --planner direct --seeds 0 1 --episodes 50 --output $O 2>&1 | tail -1 | sed "s/^/$1 $2: /"; }
T=$R/indep/bg_bank_test.pt
for c in EXPM_S3072 EXPN_S3072 EXPK_S3073 EXPL_S3073 EXPK_S3074 EXPL_S3074; do
  until [ -f $R/runs/$c/COMPLETE.json ]; do pgrep -f "run_exp.sh 5,6 EXPM" >/dev/null || { echo "training stopped before $c"; exit 1; }; sleep 20; done; sleep 5
  ev $c bg $T same; ev $c bgdiff $T different; ev $c white "" same
  CUDA_VISIBLE_DEVICES=3 ../.venv/bin/python ../indep/probe.py $R/runs/$c 2>/dev/null | tail -1 | tee -a $R/indep/probe_mnkl.jsonl
done
echo CTRL_DONE
