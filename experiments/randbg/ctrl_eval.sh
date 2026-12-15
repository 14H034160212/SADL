#!/bin/bash
# control success, white and natural (unseen) backgrounds; 100 episodes (seeds 0,1); GPU 6 only
R=/data/qbao775/sadl_verify; cd $R/SADL; mkdir -p $R/ctrl
ev(){ # cell planner bg
  O=$R/ctrl/$1_$2_$3.json; [ -f $O ] && return
  B=""; [ $3 = bg ] && B=$R/indep/bg_bank_test.pt
  SADL_EVAL_BG=$B SADL_EVAL_BG_DUMP=$R/ctrl/dump.npz timeout 3000 ../.venv/bin/python evaluate.py --gpu 6 --checkpoint $R/runs/$1/exports/tworoom --task tworoom \
    --data-dir ../hf/datasets --planner $2 --seeds 0 1 --episodes 50 --output $O 2>&1 | tail -1 | sed "s/^/$1 $2 $3: /"; }
for s in 3072 3073 3074; do for c in A B D E; do ev EXP${c}_S$s cem bg; done; done
for s in 3072 3073 3074; do for c in F G H; do
  until [ -f $R/runs/EXP${c}_S$s/COMPLETE.json ]; do sleep 20; done; sleep 5
  [ $c = F ] && ev EXPF_S$s direct white
  ev EXP${c}_S$s direct bg
  CUDA_VISIBLE_DEVICES=6 ../.venv/bin/python ../indep/probe.py $R/runs/EXP${c}_S$s 2>/dev/null | tail -1 | tee -a $R/indep/probe_fgh.jsonl
done; done
echo CTRL_DONE
