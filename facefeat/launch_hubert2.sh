#!/bin/bash
# (4a) HuBERT-style second round: retrain on units from k-means of an intermediate layer (default: layer 4) of the
# first-round model.
#   bash facefeat/launch_hubert2.sh <GPU> <causal|bidir> [layer]
# Run on this machine after the first round (hubert1_t_<kind>) has finished.
set -eu
GPU=$1; KIND=$2; LAYER=${3:-4}
REPO=$(cd "$(dirname "$0")/.." && pwd)
RUNS=${RUNS:-/autofs/diamond5/share/users/fujie/work/fujielab-fer-data/runs}
PY=${PY:-/home/fujie/venvs/fujielab-fer/bin/python}
FLAG=""; [ "$KIND" = causal ] && FLAG=--causal
KM=$RUNS/hubert_km2_t_$KIND.pt
cd "$REPO"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU setsid nohup bash -c "\
  $PY facefeat/train_hubert.py kmeans --data paraling_t --src $RUNS/hubert1_t_$KIND --layer $LAYER --K 256 --out $KM \
    > $RUNS/hubert_km2_t_$KIND.log 2>&1 && \
  PY=$PY bash facefeat/run_train.sh $GPU hubert2_t_$KIND facefeat/train_hubert.py train --targets $KM $FLAG" \
  > /dev/null 2>&1 < /dev/null &
echo "started k-means -> hubert2_t_$KIND on $(hostname -s) GPU $GPU"
