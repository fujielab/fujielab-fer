#!/bin/bash
# First round of comparison training (2026-10-06). 1-3 runs per GPU on each machine. Results in $RUNS/<name>/log.jsonl.
#   (3) tdnn, (4b) codec: a subset of base model (t, n) x baseline subtraction (none, rb60) x adversary weight (0, 0.5)
#   (4a) hubert: first-round k-means -> causal and bidirectional versions
set -eu
REPO=/autofs/diamond5/share/users/fujie/work/fujielab-fer
R="bash $REPO/facefeat/run_train.sh"
RUNS=/autofs/diamond5/share/users/fujie/work/fujielab-fer-data/runs
LEG=PY=/home/fujie/venvs/fujielab-fer-legacy/bin/python
TS=facefeat/train_seq.py
TH=facefeat/train_hubert.py

ssh silver13 "$R 0 codec_t $TS --arch codec --model t"
ssh silver7  "$R 0 codec_t_adv0 $TS --arch codec --model t --adv 0; $R 1 codec_t_rb60 $TS --arch codec --model t --data paraling_t_rb60"
ssh silver10 "$R 0 codec_n $TS --arch codec --model n"
ssh silver1  "$R 0 tdnn_t $TS --arch tdnn --model t; $R 0 tdnn_t_adv0 $TS --arch tdnn --model t --adv 0"
# (4a): k-means (first round) -> causal and bidirectional versions (on silver13, after k-means finishes)
ssh silver13 "cd $REPO && CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 setsid nohup bash -c '\
  /home/fujie/venvs/fujielab-fer/bin/python $TH kmeans --data paraling_t --K 256 --out $RUNS/hubert_km1_t.pt \
  > $RUNS/hubert_km1_t.log 2>&1 && \
  $R 0 hubert1_t_causal $TH train --targets $RUNS/hubert_km1_t.pt --causal && \
  $R 0 hubert1_t_bidir $TH train --targets $RUNS/hubert_km1_t.pt' > /dev/null 2>&1 < /dev/null &"
