"""eval_round.py の結果（jsonl）→ Markdown の表（同じ特徴は最後の結果）。

    python facefeat/summarize_eval.py [<jsonl>]
"""

import json
import sys
from pathlib import Path

P = Path(sys.argv[1] if len(sys.argv) > 1 else "/autofs/diamond5/share/users/fujie/work/fujielab-fer-data/eval/round1.jsonl")
rows = {}
for line in P.read_text().splitlines():
    r = json.loads(line)
    rows[r["feature"]] = r
cols = ["r_emo", "r_va", "r_au", "r_bs", "r_rot", "r_gaze", "r_all", "dec_r_all", "id_mhhs", "id_seamless"]
head = ["特徴", "次元", "表情", "VA", "AU", "BS", "頭", "視線", "全体", "自身の復号", "話者 MHHS %", "話者 Seamless %"]
print("| " + " | ".join(head) + " |")
print("|" + "---|" * len(head))
for name, r in rows.items():
    short = name.replace("enc:/autofs/diamond5/share/users/fujie/work/fujielab-fer-data/runs/", "enc:")
    print(f"| {short} | {r['dim']} | " + " | ".join(str(r.get(c, "–")) for c in cols) + " |")
any_r = next(iter(rows.values()), None)
if any_r:
    print(f"\n偶然の正解率: MHHS {any_r['id_mhhs_chance']} %（12 人）、Seamless {any_r['id_seamless_chance']} %（97 人）。"
          "相関は (1) の正規化した値（基準を引かない元の値）への線形の復元（検証で当てはめ、評価で測る）。"
          "「自身の復号」は codec の復号器で戻したものとモデルの入力（rb の版は基準を引いた値）との相関（全体）。")
