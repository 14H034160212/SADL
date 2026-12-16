#!/bin/bash
# LeWM, five epochs: probe first, then the CEM planner on three tests. Uses GPU 3 or 4, whichever has room.
R=/data/qbao775/sadl_verify; cd $R/SADL
CELLS="$@"
pick(){ while :; do for g in 3 4; do f=$(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits); [ "$f" -gt 25000 ] && { echo $g; return; }; done; sleep 60; done; }
ev(){ O=$R/ctrl/$1_cem_$2.json; [ -f $O ] && return; g=$(pick)
  SADL_EVAL_BG=$3 SADL_EVAL_BG_GOAL=$4 SADL_EVAL_BG_DUMP=$R/ctrl/dump_lewm_$2.npz timeout 3000 ../.venv/bin/python evaluate.py --gpu $g --checkpoint $R/runs/$1/exports/tworoom --task tworoom \
    --data-dir ../hf/datasets --planner cem --seeds 0 1 --episodes 50 --output $O 2>&1 | tail -1 | sed "s/^/$1 $2: /"; }
T=$R/indep/bg_bank_test.pt
for c in $CELLS; do
  until [ -f $R/runs/$c/COMPLETE.json ]; do kill -0 $TRAIN_PID 2>/dev/null || { sleep 5; [ -f $R/runs/$c/COMPLETE.json ] || { echo "training stopped before $c"; exit 1; }; }; sleep 20; done; sleep 5
  CUDA_VISIBLE_DEVICES=$(pick) ../.venv/bin/python ../indep/probe.py $R/runs/$c 2>/dev/null | tail -1 | tee -a $R/indep/probe_lewm5.jsonl
  ev $c bg $T same; ev $c bgdiff $T different; ev $c white "" same
done
echo CTRL_DONE
