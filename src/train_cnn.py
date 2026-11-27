"""Task 1: train the ResNet-18 head (frozen ImageNet backbone) on train, select on val.

Never loads test images.
Outputs (default --out-dir outputs):
  checkpoints/resnet18_best.pt, cnn_train_log.csv, cnn_config.json,
  cnn_val_predictions.csv, cnn_curves.png
Run: venv\\Scripts\\python src\\train_cnn.py
Dry run on a partial cache (results NOT used):
     venv\\Scripts\\python src\\train_cnn.py --epochs 2 --allow-partial --out-dir <scratch>
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, roc_auc_score  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from cnn_common import (ROOT, SPLIT_CSV, PngDataset, build_model, freeze_bn_mode,  # noqa: E402
                        missing_pngs, predict, set_seed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-hflip", action="store_true")
    ap.add_argument("--out-dir", default=str(ROOT / "outputs"))
    ap.add_argument("--allow-partial", action="store_true", help="dry run: use only images already cached")
    args = ap.parse_args()
    out = Path(args.out_dir)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    split = pd.read_csv(SPLIT_CSV)
    df = split[split.split.isin(["train", "val"])].copy()
    assert not (set(df.image_id) & set(split.loc[split.split == "test", "image_id"])), "test leaked"
    assert (df.split != "test").all()

    miss = missing_pngs(df)
    if miss and not args.allow_partial:
        raise SystemExit(f"{len(miss)} train/val PNGs missing (e.g. {miss[:3]}). Run preprocess first.")
    if miss:
        print(f"DRY RUN: skipping {len(miss)} uncached images")
        df = df[~df.image_id.isin(miss)]
    tr, va = df[df.split == "train"], df[df.split == "val"]
    print(f"train={len(tr)} (high={int(tr.label.sum())})  val={len(va)} (high={int(va.label.sum())})  device={device}")

    n, n_c = len(tr), np.bincount(tr.label, minlength=2)
    class_w = (n / (2 * n_c)).astype(np.float32)
    print(f"class weights: lower={class_w[0]:.3f} higher={class_w[1]:.3f}")

    g = torch.Generator().manual_seed(args.seed)
    tr_loader = DataLoader(PngDataset(tr, hflip=not args.no_hflip), batch_size=args.batch_size,
                           shuffle=True, generator=g, num_workers=0)
    va_loader = DataLoader(PngDataset(va), batch_size=64, shuffle=False, num_workers=0)

    model = build_model().to(device)
    n_train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_train_params == 512 * 2 + 2, n_train_params
    opt = torch.optim.AdamW(model.fc.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(class_w, device=device))

    ckpt = out / "checkpoints" / "resnet18_best.pt"
    log, best = [], (-1.0, float("inf"))
    best_epoch = None
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        freeze_bn_mode(model)
        tot, cnt = 0.0, 0
        for x, y, _ in tr_loader:
            x, y = x.to(device), y.to(device)
            loss = crit(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(y); cnt += len(y)
        prob, lab, idx = predict(model, va_loader, device)
        # weighted CE on val from probabilities (same formula as training loss)
        logp = torch.tensor(np.stack([1 - prob, prob], 1)).clamp_min(1e-7).log().to(device)
        vloss = nn.functional.nll_loss(logp, torch.tensor(lab, device=device), weight=crit.weight).item()
        pred = (prob >= 0.5).astype(int)
        bacc = balanced_accuracy_score(lab, pred)
        auc = roc_auc_score(lab, prob) if len(set(lab)) == 2 else float("nan")
        log.append({"epoch": ep, "train_loss": tot / cnt, "val_loss": vloss, "val_bal_acc": bacc, "val_auroc": auc})
        improved = (bacc > best[0]) or (bacc == best[0] and vloss < best[1])
        if improved:
            best, best_epoch = (bacc, vloss), ep
            torch.save({"state_dict": model.state_dict(), "epoch": ep, "val_bal_acc": bacc,
                        "val_auroc": auc, "args": vars(args)}, ckpt)
            vdf = va.reset_index(drop=True).iloc[idx]
            pd.DataFrame({"image_id": vdf.image_id.values, "participant_id": vdf.participant_id.values,
                          "density": vdf.density.values, "label": lab, "prob_high": prob,
                          "pred": pred}).to_csv(
                out / "cnn_val_predictions.csv", index=False)
        print(f"ep {ep:2d}  train_loss {tot / cnt:.4f}  val_loss {vloss:.4f}  val_bacc {bacc:.4f}  "
              f"val_auc {auc:.4f}{'  *' if improved else ''}")

    pd.DataFrame(log).to_csv(out / "cnn_train_log.csv", index=False)
    cfg = {**vars(args), "model": "resnet18 IMAGENET1K_V1, backbone frozen (eval mode), new fc 512->2",
           "trainable_params": n_train_params, "class_weights": {"lower": float(class_w[0]), "higher": float(class_w[1])},
           "augmentation": "none" if args.no_hflip else "horizontal flip p=0.5 (train only)",
           "threshold": 0.5, "selection": "max val balanced accuracy, tie -> lower val loss",
           "n_train": len(tr), "n_val": len(va), "best_epoch": best_epoch,
           "best_val_bal_acc": best[0], "best_val_loss": best[1],
           "torch": torch.__version__, "device": str(device), "train_seconds": round(time.time() - t0, 1)}
    (out / "cnn_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    lg = pd.DataFrame(log)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(lg.epoch, lg.train_loss, label="train"); ax[0].plot(lg.epoch, lg.val_loss, label="val")
    ax[0].set_title("weighted CE loss"); ax[0].legend(); ax[0].set_xlabel("epoch")
    ax[1].plot(lg.epoch, lg.val_bal_acc, label="val bal. acc"); ax[1].plot(lg.epoch, lg.val_auroc, label="val AUROC")
    ax[1].axvline(best_epoch, ls="--", c="gray"); ax[1].legend(); ax[1].set_xlabel("epoch")
    fig.tight_layout(); fig.savefig(out / "cnn_curves.png", dpi=110); plt.close(fig)
    print(f"\nbest epoch {best_epoch}: val bal_acc {best[0]:.4f}  -> {ckpt}")


if __name__ == "__main__":
    main()
