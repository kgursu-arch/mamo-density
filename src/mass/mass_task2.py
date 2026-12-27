r"""Stage D2: Task 2 evaluation (MC Dropout, Bayesian layer, conformal), once, on clean and blur2.

Deterministic predictions are read from the Task 1 output; that model is not run again.
Rehearsal: venv\Scripts\python src\mass\mass_task2.py --split val     -> outputs/mass/dev/task2_val (not a result)
Real test: venv\Scripts\python src\mass\mass_task2.py --split test --confirm-test  -> outputs/mass/task2/test
Existing output is never overwritten. --analyze-only continues from saved predictions without running a model.
"""
from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import torch

import mass_decision as md
import mass_models as mm
from mass_common import OUT_DIR, ROOT, sha256
from mass_task1 import OUTPUT as TASK1_OUTPUT
from mass_task1 import check_features, check_locked, md_table
from mass_task2_analysis import CONDITIONS, FRACTION, analyze, conformal_sets, entropy, set_names
from mass_task2_cal import Q_PATH, load_deterministic, one_per_patient, scaled

# content hashes (key-sorted JSON; CSV with LF line endings). Commits befb73c and bb0787f.
Q_SHA = "6aad60ae839fb4d04fce7c08dea352522ce84d6d5d14cfccf4a48599254a8c2f"
TASK1_TEST_SHA = "2277c2555319bb7b359398ab547bda92c2134d3f56efe67a4982622f1e8deac9"
EXPECTED = {"val": (78, 45), "test": (162, 64)}
OUTPUT = {"val": OUT_DIR / "dev" / "task2_val", "test": OUT_DIR / "task2" / "test"}
TABLES = ("performance", "review", "blur_differences", "method_differences", "conformal", "conformal_differences",
          "entropy_correlation", "examples")
FILES = (*(f"{t}.csv" for t in TABLES), "main_table.csv", "summary.md")
NAMES = {"deterministic": "Deterministik", "mc_dropout": "MC Dropout", "bayes": "Bayesçi katman",
         "deterministic_calibrated": "Deterministik (kalibre)"}
COND = {"clean": "Temiz", "blur2": "Blur sigma 2"}


def load_q(path=Q_PATH, expected: str = Q_SHA) -> dict:
    v = json.loads(path.read_text(encoding="utf-8"))
    if hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest() != expected:
        raise SystemExit("STOP: conformal_q.json differs from the committed version")
    return v["q"]


def load_bayes(locked: dict):
    c = locked["checkpoints"][locked["bayes_main"]]
    if sha256(ROOT / c["file"]) != c["sha256"]:
        raise SystemExit("STOP: Bayesian weights differ from the locked SHA-256")
    with np.load(ROOT / c["file"]) as z:
        ck = {k: z[k] for k in z.files}
    model = mm.BayesLinear()
    model.load_state_dict({k: torch.tensor(ck[k]) for k in ("w_mu", "w_rho", "b_mu", "b_rho")})
    return model.eval(), ck["scale_mean"], ck["scale_std"]


def read_task1(split: str) -> pd.DataFrame:
    path = TASK1_OUTPUT[split] / "predictions.csv"
    if split == "test" and hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != TASK1_TEST_SHA:
        raise SystemExit("STOP: Task 1 test predictions differ from the committed version")
    return pd.read_csv(path)


def rows(df: pd.DataFrame, condition: str, model: str, p, std, t: float, q: dict) -> pd.DataFrame:
    o = df[["key", "patient_id", "label", "density_group", "subtlety"]].reset_index(drop=True).copy()
    p = np.asarray(p, float)
    o["condition"], o["model"], o["p"], o["std"] = condition, model, p, std
    o["entropy"] = entropy(p)
    o["threshold_distance"] = -np.abs(p - t)  # larger (closer to 0) = more uncertain
    o["decision"] = (p >= t).astype(int)
    o["review_entropy_20"] = md.select_review(o.entropy, o.key, FRACTION).astype(int)
    if model in q:
        b, m = conformal_sets(p, q[model])
        o["conformal_set"], o["conformal_covered"] = set_names(p, q[model]), np.where(o.label == 1, m, b).astype(int)
    return o


def predict(split: str, locked: dict, q: dict) -> pd.DataFrame:
    df = one_per_patient(split, EXPECTED[split])
    det, mean, std = load_deterministic(locked)
    bayes, b_mean, b_std = load_bayes(locked)
    t1 = read_task1(split)
    t = {m: locked["models"][n]["threshold"] for m, n in
         (("deterministic", "deterministic"), ("mc_dropout", "mc_dropout"), ("bayes", locked["bayes_main"]))}
    out = []
    for c in CONDITIONS:
        s = t1[t1.condition == c].set_index("key").loc[df.key]
        if s.label.tolist() != df.label.tolist() or ((s.p_raw >= t["deterministic"]).astype(int) != s.decision).any():
            raise SystemExit("STOP: Task 1 predictions do not match the split or the locked threshold")
        mc = mm.mc_probs(det, scaled(c, df.key, mean, std))
        ba = mm.bayes_probs(bayes, scaled(c, df.key, b_mean, b_std))
        out += [rows(df, c, "deterministic", s.p_raw, np.nan, t["deterministic"], q),
                rows(df, c, "mc_dropout", mc.mean(0), mc.std(0), t["mc_dropout"], q),
                rows(df, c, "bayes", ba.mean(0), ba.std(0), t["bayes"], q),
                rows(df, c, "deterministic_calibrated", s.p_calibrated, np.nan, locked["calibrated_threshold"], q)]
    return pd.concat(out, ignore_index=True)


def main_table(r: dict) -> pd.DataFrame:
    perf = r["performance"].query("density_group == 'all'").set_index(["condition", "model"])
    rev = r["review"].query("density_group == 'all' and uncertainty == 'entropy'").set_index(["condition", "model"])

    def ci(x, k):
        return f"{x[k]:.3f} ({x[k + '_lo']:.3f}–{x[k + '_hi']:.3f})"

    out = []
    for c, m in perf.index:
        a = perf.loc[(c, m)]
        row = {"Koşul": COND[c], "Model": NAMES[m], "AUROC (%95 GA)": ci(a, "auroc"),
               "Dengeli doğruluk (%95 GA)": ci(a, "balanced_accuracy"), "Brier (%95 GA)": ci(a, "brier"),
               "Kaçan malign": f"{a['fn']}/{a['malignant']}", "Yanlış alarm": f"{a['fp']}/{a['n'] - a['malignant']}",
               "Hata, tümü": f"{a['error_rate']:.3f}"}
        if (c, m) in rev.index:
            v = rev.loc[(c, m)]
            row |= {"Hata, entropi %20": f"{v['kept_error_rate']:.3f}",
                    "Rastgele %20 (aralık)": f"{v['random_error_mean']:.3f} ({v['random_error_lo']:.3f}–{v['random_error_hi']:.3f})",
                    "Kaçan malign, %20 sonrası": str(v["missed_malignant"])}
        out.append(row)
    return pd.DataFrame(out).fillna("–")


def summary(r: dict, split: str) -> str:
    title = "# Görev 2, Aşama 2 sonuçları (resmi test)" if split == "test" else "# DENEME: val üzerinde prova, sonuç DEĞİLDİR"
    m = r["review"][r["review"].primary]
    lines = [f"- {NAMES[x.model]}: kalan hata {x.kept_error_rate:.3f}; rastgele {x.random_error_mean:.3f} "
             f"({x.random_error_lo:.3f}–{x.random_error_hi:.3f}); aralığın altında: {'evet' if x.below_random_range else 'hayır'}."
             for x in m.itertuples()]
    return "\n\n".join([title, "GA = güven aralığı (hasta bazlı bootstrap). İncelemeye bırakılan vakalar doğru sayılmaz.",
                        "## Ana karşılaştırma: clean, entropi %20", "\n".join(lines),
                        "## Ana tablo", md_table(main_table(r)),
                        *(x for t in TABLES for x in (f"## {t}", md_table(r[t])))]) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("val", "test"), required=True)
    ap.add_argument("--confirm-test", action="store_true", help="required for --split test")
    ap.add_argument("--analyze-only", action="store_true", help="use predictions.csv that is already saved")
    a = ap.parse_args()
    if a.split == "test" and not a.confirm_test:
        raise SystemExit("STOP: the official test needs --confirm-test")
    out = OUTPUT[a.split]
    locked, q = check_locked(), load_q()
    check_features()
    pred_path = out / "predictions.csv"
    md.refuse_existing(*(out / f for f in FILES), *([] if a.analyze_only else [pred_path]))
    if not a.analyze_only:
        md.write_once(pred_path, predict(a.split, locked, q))
    r = analyze(pd.read_csv(pred_path), q)
    for t in TABLES:
        md.write_once(out / f"{t}.csv", r[t])
    md.write_once(out / "main_table.csv", main_table(r))
    with open(out / "summary.md", "x", encoding="utf-8", newline="\n") as f:
        f.write(summary(r, a.split))
    print(f"written: {out}")


if __name__ == "__main__":
    main()
