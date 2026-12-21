r"""Stage B2: Task 1 evaluation, once per condition, with the locked deterministic model.

Rehearsal: venv\Scripts\python src\mass\mass_task1.py --split val     -> outputs/mass/dev/task1_val (not a result)
Real test: venv\Scripts\python src\mass\mass_task1.py --split test --confirm-test  -> outputs/mass/task1
Existing output is never overwritten. If the analysis fails after predictions were saved, --analyze-only
continues from the saved predictions without evaluating the model again.
"""
from __future__ import annotations

import argparse
import hashlib
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import mass_decision as md
import mass_models as mm
from mass_common import CONDITIONS, FEAT_DIR, OUT_DIR, ROOT, SPLIT_CSV, sha256
from mass_images import degrade, load_png
from mass_labels import EXPECTED
from mass_task1_analysis import analyze

LOCKED = OUT_DIR / "training" / "locked_values.json"
# SHA-256 of the parsed content (key-sorted JSON), so line-ending changes by git do not matter. Commit c16f2d2.
LOCKED_SHA = "dd5a0a0edc9085dde732e04bdf93fcb5ed2962c886b49d12ed46565c4cdd70b5"
OUTPUT = {"val": OUT_DIR / "dev" / "task1_val", "test": OUT_DIR / "task1"}
TABLES = ("performance", "paired_differences", "flips", "review", "review_curve", "hard_cases", "subtlety",
          "high_confidence_errors")
FILES = (*(f"{t}.csv" for t in TABLES), "main_table.csv", "summary.md", "review_curve.png", "high_confidence_errors.png")
TITLES = {"clean": "Temiz", "blur1": "Blur sigma 1", "blur2": "Blur sigma 2", "res112": "112 → 224", "res56": "56 → 224"}


# ---------- guards ----------
def check_locked(path=LOCKED, expected: str = LOCKED_SHA, root=ROOT) -> dict:
    """Stop unless locked_values.json and the model weights are the committed ones."""
    v = json.loads(path.read_text(encoding="utf-8"))
    if hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest() != expected:
        raise SystemExit("STOP: locked_values.json differs from the locked version")
    c = v["checkpoints"]["deterministic"]
    if sha256(root / c["file"]) != c["sha256"]:
        raise SystemExit("STOP: deterministic weights differ from the locked SHA-256")
    return v


def check_features() -> None:
    for r in pd.read_csv(OUT_DIR / "features_manifest.csv").itertuples():
        if sha256(FEAT_DIR / f"{r.name}.npz") != r.sha256:
            raise SystemExit(f"STOP: feature cache {r.name} differs from the manifest")


# ---------- predictions ----------
def build_predictions(df: pd.DataFrame, condition: str, logit, t: float, T: float, t_cal: float) -> pd.DataFrame:
    p, p_cal = mm.sigmoid(logit), mm.sigmoid(np.asarray(logit) / T)
    if not ((p >= t) == (p_cal >= t_cal)).all():
        raise SystemExit("STOP: raw and calibrated decisions differ")
    o = df[["key", "patient_id", "label", "density_group", "subtlety"]].reset_index(drop=True).copy()
    o["condition"], o["logit"], o["p_raw"], o["p_calibrated"] = condition, logit, p, p_cal
    o["decision"] = (p >= t).astype(int)
    o["uncertainty"] = -np.abs(p_cal - t_cal)  # larger (closer to 0) = more uncertain
    for f in (0.1, 0.2):
        o[f"review_{round(f * 100)}"] = md.select_review(o.uncertainty, o.key, f).astype(int)
    return o


def predict(split: str, locked: dict) -> pd.DataFrame:
    df = pd.read_csv(SPLIT_CSV)
    df = df[df.split == split]
    if (len(df), int(df.label.sum()), df.patient_id.nunique()) != EXPECTED[split]:
        raise SystemExit("STOP: split counts differ from LOCKED_RULES")
    with np.load(ROOT / locked["checkpoints"]["deterministic"]["file"]) as z:
        ck = {k: z[k] for k in z.files}
    model = mm.DropoutHead()
    model.load_state_dict({k: torch.tensor(ck[k]) for k in ("fc.weight", "fc.bias")})
    t, T, t_cal = locked["models"]["deterministic"]["threshold"], locked["temperature"], locked["calibrated_threshold"]
    out = []
    for c in CONDITIONS:
        x = (mm.load_features(c, df.key.tolist()) - ck["scale_mean"]) / ck["scale_std"]
        logit = mm.deterministic_logits(model, torch.tensor(x, dtype=torch.float32))
        out.append(build_predictions(df, c, logit, t, T, t_cal))
    return pd.concat(out, ignore_index=True)


# ---------- outputs ----------
def main_table(r: dict) -> pd.DataFrame:
    perf = r["performance"].query("density_group == 'all'").set_index("condition")
    rev = r["review"].query("density_group == 'all'").set_index(["condition", "fraction"])
    flips = r["flips"].query("density_group == 'all'").set_index("condition")

    def ci(x, k):
        return f"{x[k]:.3f} ({x[k + '_lo']:.3f}–{x[k + '_hi']:.3f})"

    rows = []
    for c in CONDITIONS:
        a, r1, r2 = perf.loc[c], rev.loc[(c, 0.1)], rev.loc[(c, 0.2)]
        rows.append({
            "Koşul": TITLES[c], "AUROC (%95 GA)": ci(a, "auroc"),
            "Dengeli doğruluk (%95 GA)": ci(a, "balanced_accuracy"), "Duyarlılık (%95 GA)": ci(a, "sensitivity"),
            "Kaçan malign": f"{a['fn']}/{a['malignant']}",
            "Temizde doğru → kaçan": "–" if c == "clean" else f"{flips.loc[c, 'tp_to_fn']}/{flips.loc[c, 'clean_tp']}",
            "Hata %0": f"{a['error_rate']:.3f}", "Hata %10": f"{r1['kept_error_rate']:.3f}",
            "Hata %20": f"{r2['kept_error_rate']:.3f}",
            "Rastgele %20 (aralık)": f"{r2['random_error_mean']:.3f} ({r2['random_error_lo']:.3f}–{r2['random_error_hi']:.3f})",
            "Kaçan malign, %20 sonrası": int(r2["missed_malignant"])})
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame) -> str:
    def fmt(v):
        return f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v)
    return "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns),
                      *("| " + " | ".join(map(fmt, row)) + " |" for row in df.itertuples(index=False))])


def summary(r: dict, split: str) -> str:
    title = "# Görev 1 sonuçları (resmi test)" if split == "test" else "# DENEME: val üzerinde prova, sonuç DEĞİLDİR"
    m = r["review"].query("primary").iloc[0]
    head = ["condition", "density_group", "n", "malignant"]
    perf = r["performance"][[*head, "auroc", "balanced_accuracy", "sensitivity", "specificity", "tp", "fn", "tn", "fp"]]
    rev = r["review"][[*head, "fraction", "reviewed", "decided_rate", "error_rate_without_review", "kept_error_rate",
                       "random_error_mean", "random_error_lo", "random_error_hi", "missed_without_review",
                       "missed_malignant", "random_missed_mean", "reviewed_that_are_errors", "below_random_range"]]
    high = r["high_confidence_errors"][["condition", "rank", "key", "error_type", "density_group", "subtlety",
                                        "p_calibrated", "uncertainty"]]
    return "\n\n".join([
        title,
        "GA = güven aralığı (hasta bazlı bootstrap). İncelemeye bırakılan vakalar doğru sayılmaz; hata oranları kalan vakalardadır.",
        "## Ana karşılaştırma: clean, %20",
        f"Kalan hata {m['kept_error_rate']:.3f}; rastgele {m['random_error_mean']:.3f} "
        f"({m['random_error_lo']:.3f}–{m['random_error_hi']:.3f}). "
        f"Rastgele aralığın altında: {'evet' if m['below_random_range'] else 'hayır'}. "
        f"İncelemesiz hataya göre azalma {m['error_reduction']:.3f} "
        f"(%95 GA {m['error_reduction_lo']:.3f}–{m['error_reduction_hi']:.3f}).",
        "## Ana tablo", md_table(main_table(r)),
        "## Performans ve yoğunluk grupları", md_table(perf),
        "## Temize göre eşleştirilmiş farklar", md_table(r["paired_differences"]),
        "## Karar değişimleri", md_table(r["flips"]),
        "## İncelemeye bırakma", md_table(rev),
        "## Zor vaka analizi", md_table(r["hard_cases"]),
        "## Subtlety (1 = zor görünür, 5 = belirgin)", md_table(r["subtlety"]),
        "## Yüksek güvenli hatalar", md_table(high)]) + "\n"


def plot_curve(curve: pd.DataFrame, path, note: str) -> None:
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.6), sharex=True, sharey=True, layout="constrained")
    for ax, c in zip(axes, CONDITIONS):
        q = curve[curve.condition == c]
        x = q.fraction * 100
        ax.fill_between(x, q.random_error_lo, q.random_error_hi, color="#d9d9d9", lw=0, label="rastgele, %2.5–97.5")
        ax.plot(x, q.random_error_mean, color="#666666", lw=1.5, ls="--", label="rastgele, ortalama")
        ax.plot(x, q.kept_error_rate, color="#257de0", lw=2, marker="o", ms=4, label="belirsizliğe göre")
        ax.set_title(TITLES[c], loc="left", fontsize=11)
        ax.set_xlabel("incelemeye bırakılan (%)")
        ax.grid(alpha=0.25, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("kalan vakalarda hata oranı")
    axes[0].set_ylim(bottom=0)
    axes[0].legend(fontsize=8, frameon=False, loc="lower left")
    if note:
        fig.suptitle(note, fontsize=11, color="#b00020")
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def plot_errors(high: pd.DataFrame, path, note: str) -> None:
    conds = list(dict.fromkeys(high.condition))
    fig, axes = plt.subplots(len(conds), 5, figsize=(12, 2.9 * len(conds)), layout="constrained", squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for r in high.itertuples():
        ax = axes[conds.index(r.condition), r.rank - 1]
        ax.imshow(degrade(load_png(r.key), r.condition), cmap="gray", vmin=0, vmax=1)
        name = r.key.replace("Mass-Training_", "").replace("Mass-Test_", "")
        ax.set_title(f"{TITLES[r.condition]} · {r.error_type} · p={r.p_calibrated:.2f}\n{name}", fontsize=8)
    if note:
        fig.suptitle(note, fontsize=11, color="#b00020")
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("val", "test"), required=True)
    ap.add_argument("--confirm-test", action="store_true", help="required for --split test")
    ap.add_argument("--analyze-only", action="store_true", help="use predictions.csv that is already saved")
    a = ap.parse_args()
    if a.split == "test" and not a.confirm_test:
        raise SystemExit("STOP: the official test needs --confirm-test")
    out = OUTPUT[a.split]
    locked = check_locked()
    check_features()
    pred_path = out / "predictions.csv"
    md.refuse_existing(*(out / f for f in FILES), *([] if a.analyze_only else [pred_path]))
    if not a.analyze_only:
        md.write_once(pred_path, predict(a.split, locked))
    r = analyze(pd.read_csv(pred_path))
    note = "" if a.split == "test" else "DENEME (val): sonuç değildir"
    for t in TABLES:
        md.write_once(out / f"{t}.csv", r[t])
    md.write_once(out / "main_table.csv", main_table(r))
    plot_curve(r["review_curve"], out / "review_curve.png", note)
    plot_errors(r["high_confidence_errors"], out / "high_confidence_errors.png", note)
    with open(out / "summary.md", "x", encoding="utf-8", newline="\n") as f:
        f.write(summary(r, a.split))
    print(f"written: {out}")


if __name__ == "__main__":
    main()
