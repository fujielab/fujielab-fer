#!/bin/bash
# Run training in the background on one GPU of this machine. Output and logs in $RUNS/<name>/ (stdout.log, pid).
#   bash facefeat/run_train.sh <GPU> <name> <script> [args for the script]
#   e.g.: bash facefeat/run_train.sh 0 codec_t facefeat/train_seq.py --arch codec --model t
# For Pascal/Maxwell GPUs (1080 Ti, TITAN X) use PY=~/venvs/fujielab-fer-legacy/bin/python (torch 2.8 cu126).
# Stop: kill -- -$(cat $RUNS/<name>/pid)
set -eu
GPU=$1; NAME=$2; SCRIPT=$3; shift 3
REPO=$(cd "$(dirname "$0")/.." && pwd)
RUNS=${RUNS:-/autofs/diamond5/share/users/fujie/work/fujielab-fer-data/runs}
if [ -z "${PY:-}" ]; then
  if [ -x /home/fujie/venvs/fujielab-fer/bin/python ] && [ "$(hostname -s)" != silver1 ]; then
    PY=/home/fujie/venvs/fujielab-fer/bin/python
  else
    PY=$REPO/.venv/bin/python
  fi
fi
OUT=$RUNS/$NAME
mkdir -p "$OUT"
cd "$REPO"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  setsid nohup "$PY" "$SCRIPT" "$@" --out "$OUT" >> "$OUT/stdout.log" 2>&1 < /dev/null &
echo $! > "$OUT/pid"
echo "$(hostname -s):$GPU $(date '+%F %T') $PY $SCRIPT $* --out $OUT" >> "$OUT/launch.txt"
echo "started $NAME on $(hostname -s) GPU $GPU (pid $(cat "$OUT/pid"))"
