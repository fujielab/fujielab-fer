"""eval_round.py results (jsonl) -> Markdown table (the latest result for each feature).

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
head = ["feature", "dim", "expr", "VA", "AU", "BS", "head", "gaze", "all", "self-decode", "spk MHHS %",
        "spk Seamless %"]
print("| " + " | ".join(head) + " |")
print("|" + "---|" * len(head))
for name, r in rows.items():
    short = name.replace("enc:/autofs/diamond5/share/users/fujie/work/fujielab-fer-data/runs/", "enc:")
    print(f"| {short} | {r['dim']} | " + " | ".join(str(r.get(c, "-")) for c in cols) + " |")
any_r = next(iter(rows.values()), None)
if any_r:
    print(f"\nChance accuracy: MHHS {any_r['id_mhhs_chance']} % (12 people), Seamless {any_r['id_seamless_chance']} % (97 people). "
          "Correlations are for linear reconstruction of the normalized (1) values (original values without baseline "
          "subtraction; fit on val, measured on test). "
          "\"self-decode\" is the correlation (all) between the output of the codec's own decoder and the model input "
          "(baseline-subtracted values for the rb versions).")
