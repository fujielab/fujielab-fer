#!/bin/bash
# 1 回目の比較の学習（2026-10-06）。各マシンで GPU 1 枚に 1〜3 本。結果は $RUNS/<名前>/log.jsonl。
#   (3) tdnn・(4b) codec: 土台のモデル（t・n）× 基準の引き算（なし・rb60）× 敵の重み（0・0.5）の一部
#   (4a) hubert: 1 回目の k-means → 因果版・双方向版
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
# (4a): k-means（1 回目）→ 因果版・双方向版（silver13 で、k-means が済んでから）
ssh silver13 "cd $REPO && CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 setsid nohup bash -c '\
  /home/fujie/venvs/fujielab-fer/bin/python $TH kmeans --data paraling_t --K 256 --out $RUNS/hubert_km1_t.pt \
  > $RUNS/hubert_km1_t.log 2>&1 && \
  $R 0 hubert1_t_causal $TH train --targets $RUNS/hubert_km1_t.pt --causal && \
  $R 0 hubert1_t_bidir $TH train --targets $RUNS/hubert_km1_t.pt' > /dev/null 2>&1 < /dev/null &"
