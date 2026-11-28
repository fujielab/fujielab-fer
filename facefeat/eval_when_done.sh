#!/bin/bash
# When a run finishes (the last step's evaluation appears in log.jsonl), run eval_round.py on it.
#   bash facefeat/eval_when_done.sh <run name> [@k suffixes appended to the feature name ...]
#   e.g.: bash facefeat/eval_when_done.sh codec_t "" @2 @4
# Results go to the jsonl EVAL_OUT (default: eval_round.py's default).
set -u
NAME=$1; shift
REPO=$(cd "$(dirname "$0")/.." && pwd)
D=/autofs/diamond5/share/users/fujie/work/fujielab-fer-data
RUN=$D/runs/$NAME
until [ -f "$RUN/args.json" ]; do sleep 60; done      # runs that have not started yet (e.g. ones that start after k-means)
STEPS=$(python3 -c "import json;print(json.load(open('$RUN/args.json'))['steps'])")
until grep -q "\"step\": $STEPS[,}]" "$RUN/log.jsonl" 2>/dev/null; do sleep 60; done
sleep 30
FEATS=""
for k in "${@:-}"; do FEATS="$FEATS,enc:$RUN$k"; done
cd "$REPO"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0} OMP_NUM_THREADS=4 \
  .venv/bin/python facefeat/eval_round.py --feats "${FEATS#,}" ${EVAL_OUT:+--out "$EVAL_OUT"} >> "$D/eval/log_$NAME.txt" 2>&1
