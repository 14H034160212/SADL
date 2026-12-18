#!/bin/bash
# Usage: run_exp.sh GPUS CELL...   (two GPUs, e.g. 3,5)
G=$1; shift
cd /data/qbao775/sadl_verify/SADL
for CELL in "$@"; do
  OUT=/data/qbao775/sadl_verify/runs/$CELL
  [ -f $OUT/COMPLETE.json ] && { echo "$CELL done"; continue; }
  MODE=$(python3 -c "import json;print(json.load(open('/data/qbao775/sadl_verify/exp_matrix.json'))['$CELL']['pixel_mode'])")
  echo "$(date +%T) start $CELL ramp=${SADL_BG_RAMP:-0} mixramp=${SADL_BG_MIXRAMP:-0} mode=$MODE resample=${SADL_BG_RESAMPLE:-0} gpus=$G"; nvidia-smi -i $G --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
  RES=""; [ -f $OUT/last.ckpt ] && RES=--resume
  CUDA_VISIBLE_DEVICES=$G PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 INTACT_HDF5_STRIDED_READ=1 INTACT_SKIP_UNUSED_PATCH_MEAN=1 \
  TORCHINDUCTOR_CACHE_DIR=$PWD/.cache/inductor TRITON_CACHE_DIR=$PWD/.cache/triton MPLCONFIGDIR=$PWD/.cache/matplotlib \
  SADL_PIXEL_MODE=$MODE SADL_MEAN_FRAME=/data/qbao775/sadl_verify/indep/tworoom_mean.npy SADL_BG_BANK=/data/qbao775/sadl_verify/indep/bg_bank_train.pt \
  ../.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 src/train_mixed.py --cell $CELL \
     --matrix /data/qbao775/sadl_verify/exp_matrix.json --datasets /data/qbao775/sadl_verify/ds_tworoom.json --output $OUT $RES \
     > /data/qbao775/sadl_verify/logs_$CELL.txt 2>&1
  echo "$(date +%T) end $CELL rc=$? complete=$([ -f $OUT/COMPLETE.json ] && echo yes || echo no)"
done
echo ALL_FINISHED
