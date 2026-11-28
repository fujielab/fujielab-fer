#!/bin/bash
# Run face-feature extraction in the background on one GPU of this machine (competing with other machines/processes
# for the videos in the manifest).
#   bash facefeat/run_extract.sh <GPU> <index of this process on the same GPU> [extra args for extract.py run]
#   e.g.: bash facefeat/run_extract.sh 0 1 --corpora mhhs_hh,noxi
# Stop: kill -- -$(cat $OUT/pid_<host>_gpu<GPU>.<n>); all: for p in $OUT/pid_<host>_*; do kill -- -$(cat $p); done
set -eu
GPU=$1; INST=$2; shift 2
REPO=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:-/autofs/diamond5/share/users/fujie/work/fujielab-fer-data/seqfeat}
if [ -x /home/fujie/venvs/fujielab-fer/bin/python ] && [ "$(hostname -s)" != silver1 ]; then
  PY=/home/fujie/venvs/fujielab-fer/bin/python
else
  PY=$REPO/.venv/bin/python
fi
TAG="$(hostname -s)_gpu$GPU.$INST"
cd "$REPO"
CUDA_VISIBLE_DEVICES=$GPU setsid nohup "$PY" facefeat/extract.py run --out "$OUT" --gpu "$GPU.$INST" --shuffle "$@" \
    > "$OUT/stdout_$TAG.log" 2>&1 < /dev/null &
echo $! > "$OUT/pid_$TAG"
echo "started $TAG (pid $(cat "$OUT/pid_$TAG"))"
