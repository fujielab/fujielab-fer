#!/bin/bash
# 抽出の進み具合: プロセスごとの完了数・エラー数・直近の速さ、全体の完了数
O=${OUT:-/autofs/diamond5/share/users/fujie/work/fujielab-fer-data/seqfeat}
for f in "$O"/stdout_*.log; do
  t=$(basename "$f" .log); t=${t#stdout_}
  last=$(grep -a 'fr/s' "$f" | tail -1 | grep -o '[0-9]* fr/s（累計[^）]*）')
  err=$(grep -a -c ' ERROR ' "$f"); tb=$(grep -a -c 'Traceback' "$f")
  printf "%-18s done %4s  err %3s  tb %s  %s\n" "$t" "$(grep -a -c 'fr/s' "$f")" "$err" "$tb" "$last"
done
echo "npz $(find "$O" -name '*.npz' | wc -l) / $(wc -l < "$O/manifest.jsonl")  lock $(find "$O" -name '*.lock' | wc -l)  err $(find "$O" -name '*.err' | wc -l)  size $(du -sh "$O" 2>/dev/null | cut -f1)"
