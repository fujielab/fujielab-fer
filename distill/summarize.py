"""Tabulate the log.jsonl of distillation training runs.

    python distill/summarize.py /home/fujie/data/runs/atto_t512 [/home/fujie/data/runs/nano_t512 ...] [--last]
"""

import json
import sys
from pathlib import Path

COLS = [("val_emo_agree", "agree", "5.1f"), ("raf_ua", "RAF UA", "6.2f"), ("affectnet_ua", "AN UA", "6.2f"),
        ("affectnet_ccc_v", "CCC V", "6.3f"), ("affectnet_ccc_a", "CCC A", "6.3f"),
        ("disfa_au_f1", "DISFA F1", "8.1f"), ("disfa_au_auc", "AUC", "5.1f"),
        ("emotionet_au_f1", "ENet F1", "7.1f"), ("emotionet_au_auc", "AUC", "5.1f"),
        ("val_mesh_px", "mesh px", "7.2f"), ("val_gaze_deg", "gaze deg", "6.2f")]
TEACHER = {"raf_ua": "raf_ua_teacher", "affectnet_ua": "affectnet_ua_teacher", "affectnet_ccc_v": "affectnet_ccc_v_teacher",
           "disfa_au_f1": "disfa_au_f1_teacher", "disfa_au_auc": "disfa_au_auc_teacher",
           "emotionet_au_f1": "emotionet_au_f1_teacher", "emotionet_au_auc": "emotionet_au_auc_teacher"}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    last = "--last" in sys.argv
    head = f"{'run':12s} {'ep':>3s} " + " ".join(f"{h:>{len(format(0, f))}s}" for _, h, f in COLS)
    print(head)
    teacher = None
    for d in args:
        rows = [json.loads(line) for line in open(Path(d) / "log.jsonl")]
        teacher = teacher or rows[-1]
        for r in rows[-1:] if last else rows:
            print(f"{Path(d).name:12s} {r['epoch']:3d} "
                  + " ".join(format(r.get(k, float("nan")), f).rjust(len(format(0, f))) for k, _, f in COLS))
    if teacher:
        print(f"{'teacher':12s} {'':>3s} " + " ".join(
            (format(teacher[TEACHER[k]], f) if k in TEACHER else "").rjust(len(format(0, f))) for k, _, f in COLS))


if __name__ == "__main__":
    main()
