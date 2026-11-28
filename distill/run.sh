#!/bin/bash
# Run one distillation training job in the background on one GPU (for silver7).
#   bash distill/run.sh <name> <GPU> [extra args for train.py...]
#   e.g.: bash distill/run.sh atto 0 --backbone convnextv2_atto.fcmae_ft_in1k --bs 192 --lr 1.5e-3
# Output: $RUNS/<name>/ (log.jsonl, student_epNN.safetensors, last.pt); stdout goes to $RUNS/<name>/stdout.log.
# Stop: kill -- -$(cat $RUNS/<name>/pid)
set -eu
NAME=$1; GPU=$2; shift 2
REPO=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-/home/fujie/venvs/fujielab-fer/bin/python}
DATA=${DATA:-/home/fujie/data/fer_distill}
RUNS=${RUNS:-/home/fujie/data/runs}
BENCHPACK=${BENCHPACK:-/autofs/diamond5/share/users/fujie/work/fujielab-fer-data/benchpack.pkl}
TEACHER=${TEACHER:-/home/fujie/data/weights/face_multitask_v28.safetensors}
mkdir -p "$RUNS/$NAME"
cd "$REPO"
CUDA_VISIBLE_DEVICES=$GPU setsid nohup "$PY" distill/train.py --data "$DATA" --benchpack "$BENCHPACK" \
    --teacher "$TEACHER" --out "$RUNS/$NAME" "$@" > "$RUNS/$NAME/stdout.log" 2>&1 < /dev/null &
echo $! > "$RUNS/$NAME/pid"
echo "started $NAME on GPU $GPU (pid $(cat "$RUNS/$NAME/pid"))"
