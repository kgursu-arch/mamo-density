r"""Stage D1: split conformal threshold q from the 84 calibration cases (LOCKED_RULES section 7). No test case is read.

q comes from the deterministic model (primary). The same rule on the MC Dropout mean gives a secondary q.
Outputs (write-once): outputs/mass/task2/conformal_q.json, cal_scores.csv
Run: venv\Scripts\python src\mass\mass_task2_cal.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

import mass_decision as md
import mass_models as mm
from mass_common import OUT_DIR, ROOT, SPLIT_CSV
from mass_task1 import check_features, check_locked

OUT = OUT_DIR / "task2"
Q_PATH = OUT / "conformal_q.json"
EXPECTED_CAL = (84, 42)  # cases, malignant


def true_class_score(y, p) -> np.ndarray:
    """1 - p(true class); p is the malignant probability."""
    return np.where(np.asarray(y) == 1, 1 - np.asarray(p, float), np.asarray(p, float))


def conformal_rank(n: int) -> int:
    """ceil((n + 1) x 0.9) in integer arithmetic."""
    return -(-(n + 1) * 9 // 10)


def conformal_q(scores) -> float:
    s = np.sort(np.asarray(scores, float))
    k = conformal_rank(len(s))
    return float(s[k - 1]) if k <= len(s) else 1.0  # too few cases: every class is always included


def one_per_patient(split: str, expected: tuple) -> pd.DataFrame:
    df = pd.read_csv(SPLIT_CSV)
    df = df[(df.split == split) & df.one_per_patient].reset_index(drop=True)
    if (len(df), int(df.label.sum())) != expected or df.patient_id.duplicated().any():
        raise SystemExit(f"STOP: {split} counts differ from LOCKED_RULES")
    return df


def load_deterministic(locked: dict):
    with np.load(ROOT / locked["checkpoints"]["deterministic"]["file"]) as z:
        ck = {k: z[k] for k in z.files}
    model = mm.DropoutHead()
    model.load_state_dict({k: torch.tensor(ck[k]) for k in ("fc.weight", "fc.bias")})
    return model.eval(), ck["scale_mean"], ck["scale_std"]


def scaled(condition: str, keys, mean, std) -> torch.Tensor:
    return torch.tensor((mm.load_features(condition, list(keys)) - mean) / std, dtype=torch.float32)


def main() -> None:
    locked = check_locked()
    check_features()
    md.refuse_existing(Q_PATH, OUT / "cal_scores.csv")
    df = one_per_patient("cal", EXPECTED_CAL)
    model, mean, std = load_deterministic(locked)
    x = scaled("clean", df.key, mean, std)
    o = df[["key", "patient_id", "label", "density_group"]].copy()
    o["p_deterministic"] = mm.sigmoid(mm.deterministic_logits(model, x))
    o["p_mc_dropout"] = mm.mc_probs(model, x).mean(0)
    q = {}
    for m in ("deterministic", "mc_dropout"):
        o[f"score_{m}"] = true_class_score(o.label, o[f"p_{m}"])
        q[m] = conformal_q(o[f"score_{m}"])
    md.write_once(OUT / "cal_scores.csv", o)
    md.write_once(Q_PATH, {"n_cal": len(df), "rank": conformal_rank(len(df)), "target_coverage": 0.9,
                           "primary": "deterministic", "secondary": "mc_dropout", "q": q})
    print(Q_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
