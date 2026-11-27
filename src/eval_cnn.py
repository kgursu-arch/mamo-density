"""Task 1: evaluate the best ResNet-18 checkpoint ONCE on the held-out test set.

Outputs (in --out-dir, default outputs):
  cnn_test_metrics.json (incl. 95% bootstrap CIs and majority-class baseline),
  cnn_test_predictions.csv, cnn_confusion_matrix.png/.csv, errors/*.png
Refuses to run again if cnn_test_metrics.json exists (use --force and log it in DEVIATIONS.md).
Dry run (code check without touching test): --split val --out-dir <scratch>
Run: venv\\Scripts\\python src\\eval_cnn.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,  # noqa: E402
                             roc_auc_score)
from torch.utils.data import DataLoader  # noqa: E402

from cnn_common import ROOT, SPLIT_CSV, PngDataset, build_model, missing_pngs, predict, set_seed  # noqa: E402

N_BOOT, BOOT_SEED = 1000, 42
CLASS_NAMES = ["lower (1-2)", "higher (3-4)"]


def metrics(y: np.ndarray, prob: np.ndarray, pred: np.ndarray) -> dict:
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "auroc": float(roc_auc_score(y, prob)) if len(set(y)) == 2 else float("nan"),
        "accuracy": float(accuracy_score(y, pred)),
        "sensitivity_higher": float(tp / (tp + fn)) if tp + fn else float("nan"),
        "specificity_lower": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def bootstrap_ci(y: np.ndarray, prob: np.ndarray, pred: np.ndarray) -> dict:
    """95% percentile CI, image-level resampling with replacement."""
    rng = np.random.default_rng(BOOT_SEED)
    n, bacc, auc = len(y), [], []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        if len(set(y[i])) < 2:
            continue
        bacc.append(balanced_accuracy_score(y[i], pred[i]))
        auc.append(roc_auc_score(y[i], prob[i]))
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return {"n_boot": N_BOOT, "n_valid": len(bacc), "seed": BOOT_SEED, "unit": "image",
            "balanced_accuracy_95ci": ci(bacc), "auroc_95ci": ci(auc)}


def save_errors(preds: pd.DataFrame, out: Path) -> pd.DataFrame:
    err_dir = out / "errors"
    err_dir.mkdir(exist_ok=True)
    fn = preds[(preds.label == 1) & (preds.pred == 0)].sort_values("prob_high").head(2)            # missed higher
    fp = preds[(preds.label == 0) & (preds.pred == 1)].sort_values("prob_high", ascending=False).head(2)  # false higher
    errs = pd.concat([fp.assign(error="FP: true lower, predicted higher"),
                      fn.assign(error="FN: true higher, predicted lower")], ignore_index=True)
    if errs.empty:
        print("no errors to show")
        return errs
    fig, axes = plt.subplots(1, len(errs), figsize=(4 * len(errs), 4.6), squeeze=False)
    for ax, r in zip(axes[0], errs.itertuples()):
        im = Image.open(ROOT / "data" / "cache_512" / f"{r.image_id}.png")
        im.save(err_dir / f"{r.image_id}.png")
        ax.imshow(im, cmap="gray", vmin=0, vmax=255); ax.axis("off")
        ax.set_title(f"{r.image_id}\n{r.error}\ndensity={r.density}  p(high)={r.prob_high:.2f}", fontsize=8)
    fig.tight_layout(); fig.savefig(err_dir / "errors_panel.png", dpi=110, bbox_inches="tight"); plt.close(fig)
    errs[["image_id", "density", "label", "prob_high", "pred", "error"]].to_csv(err_dir / "errors.csv", index=False)
    return errs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "outputs"))
    ap.add_argument("--split", default="test", choices=["test", "val"], help="val only for dry runs")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--allow-partial", action="store_true", help="dry run only")
    args = ap.parse_args()
    out = Path(args.out_dir)
    tag = "test" if args.split == "test" else "dryrun_val"
    metrics_path = out / f"cnn_{tag}_metrics.json"
    if args.split == "test" and metrics_path.exists() and not args.force:
        raise SystemExit(f"{metrics_path} exists: test set was already evaluated. "
                         "Re-running needs --force and an entry in DEVIATIONS.md.")
    if args.split == "test" and args.allow_partial:
        raise SystemExit("--allow-partial is not allowed on the test set")

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = pd.read_csv(SPLIT_CSV)
    df = split[split.split == args.split]
    miss = missing_pngs(df)
    if miss and not args.allow_partial:
        raise SystemExit(f"{len(miss)} {args.split} PNGs missing. Run preprocess first.")
    df = df[~df.image_id.isin(miss)].reset_index(drop=True)

    ckpt = torch.load(out / "checkpoints" / "resnet18_best.pt", map_location=device)
    model = build_model().to(device)
    model.load_state_dict(ckpt["state_dict"])
    prob, y, idx = predict(model, DataLoader(PngDataset(df), batch_size=64, shuffle=False), device)
    pred = (prob >= 0.5).astype(int)
    d = df.iloc[idx].reset_index(drop=True)
    preds = pd.DataFrame({"image_id": d.image_id, "participant_id": d.participant_id, "density": d.density,
                          "label": y, "prob_high": prob, "pred": pred})
    preds.to_csv(out / f"cnn_{tag}_predictions.csv", index=False)

    tr_labels = split.loc[split.split == "train", "label"]
    majority = int(tr_labels.value_counts().idxmax())
    base_pred = np.full_like(y, majority)
    res = {
        "split": args.split, "n_images": int(len(y)), "n_higher": int(y.sum()),
        "checkpoint_epoch": int(ckpt["epoch"]), "checkpoint_val_bal_acc": float(ckpt["val_bal_acc"]),
        "threshold": 0.5,
        "cnn": {**metrics(y, prob, pred), "bootstrap": bootstrap_ci(y, prob, pred)},
        "majority_baseline": {"predicts": CLASS_NAMES[majority],
                              **metrics(y, np.full(len(y), float(majority)), base_pred)},
    }
    res["majority_baseline"]["auroc"] = 0.5  # constant score -> no ranking ability
    metrics_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    cm = confusion_matrix(y, pred, labels=[0, 1])
    pd.DataFrame(cm, index=[f"true {c}" for c in CLASS_NAMES],
                 columns=[f"pred {c}" for c in CLASS_NAMES]).to_csv(out / f"cnn_{tag}_confusion_matrix.csv")
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", color="white" if v > cm.max() / 2 else "black", fontsize=13)
    ax.set_xticks([0, 1], [f"pred\n{c}" for c in CLASS_NAMES], fontsize=8)
    ax.set_yticks([0, 1], [f"true\n{c}" for c in CLASS_NAMES], fontsize=8)
    ax.set_title(f"ResNet-18 head, {args.split} (n={len(y)})", fontsize=9)
    fig.tight_layout(); fig.savefig(out / f"cnn_{tag}_confusion_matrix.png", dpi=120); plt.close(fig)

    save_errors(preds, out)

    c, b = res["cnn"], res["majority_baseline"]
    ci = c["bootstrap"]
    print(f"{args.split}: n={len(y)} (higher={int(y.sum())})")
    print(f"CNN      bal_acc {c['balanced_accuracy']:.4f} [{ci['balanced_accuracy_95ci'][0]:.3f}, "
          f"{ci['balanced_accuracy_95ci'][1]:.3f}]  AUROC {c['auroc']:.4f} [{ci['auroc_95ci'][0]:.3f}, "
          f"{ci['auroc_95ci'][1]:.3f}]  acc {c['accuracy']:.4f}  sens {c['sensitivity_higher']:.3f}  "
          f"spec {c['specificity_lower']:.3f}")
    print(f"Majority bal_acc {b['balanced_accuracy']:.4f}  AUROC 0.5  acc {b['accuracy']:.4f}  ({b['predicts']})")
    print("confusion [[tn fp],[fn tp]]:", cm.tolist())


if __name__ == "__main__":
    main()
