#!/bin/bash
# run が終わったら（log.jsonl に最後の step の評価が出たら）eval_round.py に掛ける。
#   bash facefeat/eval_when_done.sh <run の名前> [特徴の名前の後ろに付ける @k ...]
#   例: bash facefeat/eval_when_done.sh codec_t "" @2 @4
# 結果の jsonl は EVAL_OUT（省略時は eval_round.py の既定）。
set -u
NAME=$1; shift
REPO=$(cd "$(dirname "$0")/.." && pwd)
D=/autofs/diamond5/share/users/fujie/work/fujielab-fer-data
RUN=$D/runs/$NAME
until [ -f "$RUN/args.json" ]; do sleep 60; done      # まだ始まっていない run（k-means の後に始まるものなど）
STEPS=$(python3 -c "import json;print(json.load(open('$RUN/args.json'))['steps'])")
until grep -q "\"step\": $STEPS[,}]" "$RUN/log.jsonl" 2>/dev/null; do sleep 60; done
sleep 30
FEATS=""
for k in "${@:-}"; do FEATS="$FEATS,enc:$RUN$k"; done
cd "$REPO"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0} OMP_NUM_THREADS=4 \
  .venv/bin/python facefeat/eval_round.py --feats "${FEATS#,}" ${EVAL_OUT:+--out "$EVAL_OUT"} >> "$D/eval/log_$NAME.txt" 2>&1
