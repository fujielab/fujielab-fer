#!/bin/bash
# 1 枚の GPU で、蒸留の学習を順に（前が終わってから次を）走らせる。
#   bash distill/run_queue.sh <GPU> <名前1> "<train.py の引数1>" [<名前2> "<引数2>" ...]
#   例: bash distill/run_queue.sh 0 femto_t512 "--backbone convnextv2_femto.fcmae_ft_in1k" pico_t512 "--backbone ..."
# 各 run の出力・pid は distill/run.sh と同じ（$RUNS/<名前>/）。キュー全体を止める: kill -- -$(cat $RUNS/queue_gpu<GPU>.pid)
set -eu
GPU=$1; shift
REPO=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-/home/fujie/venvs/fujielab-fer/bin/python}
DATA=${DATA:-/home/fujie/data/fer_distill}
RUNS=${RUNS:-/home/fujie/data/runs}
BENCHPACK=${BENCHPACK:-/autofs/diamond5/share/users/fujie/work/fujielab-fer-data/benchpack.pkl}
TEACHER=${TEACHER:-/home/fujie/data/weights/face_multitask_v28.safetensors}
mkdir -p "$RUNS"
JOBS=""
while [ $# -ge 2 ]; do
    NAME=$1; ARGS=$2; shift 2
    mkdir -p "$RUNS/$NAME"
    JOBS+="echo \$\$ > '$RUNS/$NAME/pid'; CUDA_VISIBLE_DEVICES=$GPU '$PY' distill/train.py --data '$DATA' --benchpack '$BENCHPACK' --teacher '$TEACHER' --out '$RUNS/$NAME' $ARGS > '$RUNS/$NAME/stdout.log' 2>&1 < /dev/null; "
done
cd "$REPO"
setsid nohup bash -c "$JOBS" > "$RUNS/queue_gpu$GPU.log" 2>&1 < /dev/null &
echo $! > "$RUNS/queue_gpu$GPU.pid"
echo "queue on GPU $GPU started (pid $(cat "$RUNS/queue_gpu$GPU.pid"))"
