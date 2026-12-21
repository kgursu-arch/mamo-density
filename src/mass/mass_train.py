r"""Stage B1: train both heads, then fix T and the three thresholds on val. Never touches cal or test labels.

Outputs: outputs/mass/training/ (write-once) and data/mass/checkpoints/ (git-ignored).
Run: venv\Scripts\python src\mass\mass_train.py
"""
from __future__ import annotations

import copy

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

import mass_decision as md
import mass_models as mm
from mass_common import CACHE, OUT_DIR, SEED, sha256

TRAIN_DIR = OUT_DIR / "training"
CKPT_DIR = CACHE / "checkpoints"
LR, BATCH = 1e-3, 64
DET = {"epochs": 200, "patience": 20, "weight_decay": 1e-2}
BAYES = {"epochs": 300, "patience": 50, "warmup": 50}


def batches(n: int):
    return torch.randperm(n).split(BATCH)


def train_deterministic(d: dict, seed: int):
    torch.manual_seed(seed)
    model = mm.DropoutHead()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=DET["weight_decay"])
    log, best = [], (float("inf"), 0, None)
    for epoch in range(1, DET["epochs"] + 1):
        model.train()
        total = 0.0
        for b in batches(len(d["x_train"])):
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(d["x_train"][b]), d["y_train"][b])
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        v = md.nll(d["y_val"], mm.sigmoid(mm.deterministic_logits(model, d["x_val"])))
        log.append({"epoch": epoch, "train_bce": total / len(d["x_train"]), "val_nll": v})
        if v < best[0]:
            best = (v, epoch, copy.deepcopy(model.state_dict()))
        elif epoch - best[1] >= DET["patience"]:
            break
    model.load_state_dict(best[2])
    model.eval()
    return model, best[1], pd.DataFrame(log)


def train_bayes(d: dict, beta_max: float, seed: int = SEED):
    torch.manual_seed(seed)
    model = mm.BayesLinear()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    log, best = [], (float("inf"), BAYES["warmup"], None)
    for epoch in range(1, BAYES["epochs"] + 1):
        beta = beta_max * min(1.0, epoch / BAYES["warmup"])
        total = 0.0
        for b in batches(len(d["x_train"])):
            opt.zero_grad()
            bce = F.binary_cross_entropy_with_logits(model(d["x_train"][b]), d["y_train"][b])
            (bce + beta * model.kl() / d["n_train"]).backward()
            opt.step()
            total += bce.item() * len(b)
        v = md.nll(d["y_val"], mm.bayes_probs(model, d["x_val"]).mean(0))
        log.append({"epoch": epoch, "beta": beta, "train_bce": total / len(d["x_train"]),
                    "kl": model.kl().item(), "val_nll": v})
        if epoch >= BAYES["warmup"]:
            if v < best[0]:
                best = (v, epoch, copy.deepcopy(model.state_dict()))
            elif epoch - best[1] >= BAYES["patience"]:
                break
    model.load_state_dict(best[2])
    return model, best[1], pd.DataFrame(log)


def val_summary(y, p, t) -> dict:
    pred = p >= t
    return {"threshold": t, "val_nll": md.nll(y, p), "val_auroc": float(roc_auc_score(y, p)),
            "val_balanced_accuracy": md.balanced_accuracy(y, pred),
            "val_sensitivity": float(pred[y == 1].mean()), "val_specificity": float((~pred[y == 0]).mean())}


def save_ckpt(name: str, model, d: dict) -> dict:
    path = CKPT_DIR / f"{name}.npz"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(path, scale_mean=d["mean"], scale_std=d["std"], **{k: v.numpy() for k, v in model.state_dict().items()})
    return {"file": f"data/mass/checkpoints/{name}.npz", "sha256": sha256(path)}


def plot_curves(logs: list, base: float, path) -> None:
    fig, axes = plt.subplots(1, len(logs), figsize=(5.6 * len(logs), 3.8), layout="constrained", squeeze=False)
    for ax, (title, log, ep) in zip(axes[0], logs):
        ax.plot(log.epoch, log.train_bce, color="#257de0", lw=2, label="train BCE (dropout / ağırlık örneği açık)")
        ax.plot(log.epoch, log.val_nll, color="#f47230", lw=2, label="val NLL")
        ax.axhline(base, color="#666666", lw=1, ls=":", label=f"sabit tahmin, val NLL {base:.3f}")
        ax.axvline(ep, color="#191919", lw=1, ls="--", label=f"seçilen epoch {ep}")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("epoch")
        ax.set_ylabel("kayıp")
        ax.grid(alpha=0.25, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8, frameon=False)
    fig.savefig(path, dpi=150, facecolor="white")


def main() -> None:
    names = ["det_log.csv", "val_predictions.csv", "seed_sensitivity.csv", "locked_values.json", "curves.png",
             "bayes_beta1_log.csv", "bayes_beta0.1_log.csv"]
    md.refuse_existing(*(TRAIN_DIR / n for n in names),
                       *(CKPT_DIR / f"{n}.npz" for n in ("deterministic", "bayes_beta1", "bayes_beta0.1")))
    torch.use_deterministic_algorithms(True)
    d = mm.load_train_val()
    y = d["y_val"]
    base = md.nll(y, np.full(len(y), d["train_rate"]))

    det, det_ep, det_log = train_deterministic(d, SEED)
    bayes, runs = {}, [1.0]
    for beta in runs:
        m, ep, log = train_bayes(d, beta)
        p = mm.bayes_probs(m, d["x_val"])
        bayes[beta] = (m, ep, log, p)
        if beta == 1.0 and not md.nll(y, p.mean(0)) < base:  # locked fallback rule, val only
            runs.append(0.1)
    main_beta = runs[-1]

    z = mm.deterministic_logits(det, d["x_val"])
    p_det, mc = mm.sigmoid(z), mm.mc_probs(det, d["x_val"])
    probs = {"deterministic": p_det, "mc_dropout": mc.mean(0), **{f"bayes_beta{b:g}": v[3].mean(0) for b, v in bayes.items()}}
    res = {k: val_summary(y, p, md.choose_threshold(y, p)) for k, p in probs.items()}
    T = md.fit_temperature(y, z)
    p_cal, t_cal = mm.sigmoid(z / T), md.calibrated_threshold(res["deterministic"]["threshold"], T)
    assert ((p_det >= res["deterministic"]["threshold"]) == (p_cal >= t_cal)).all()

    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    seeds = []
    for s in range(5):  # val-only sensitivity check; never used for selection or testing
        m, ep, log = train_deterministic(d, s)
        p = mm.sigmoid(mm.deterministic_logits(m, d["x_val"]))
        seeds.append({"seed": s, "epoch": ep, "epochs_run": len(log), **val_summary(y, p, md.choose_threshold(y, p))})
    md.write_once(TRAIN_DIR / "seed_sensitivity.csv", pd.DataFrame(seeds))
    md.write_once(TRAIN_DIR / "det_log.csv", det_log)
    for b, v in bayes.items():
        md.write_once(TRAIN_DIR / f"bayes_beta{b:g}_log.csv", v[2])
    pred = d["val"][["key", "patient_id", "label", "density_group"]].copy()
    pred["logit_deterministic"], pred["p_calibrated"] = z, p_cal
    for k, p in probs.items():
        pred[f"p_{k}"] = p
    pred["std_mc_dropout"] = mc.std(0)
    for b, v in bayes.items():
        pred[f"std_bayes_beta{b:g}"] = v[3].std(0)
    md.write_once(TRAIN_DIR / "val_predictions.csv", pred)

    ck = {"deterministic": save_ckpt("deterministic", det, d),
          **{f"bayes_beta{b:g}": save_ckpt(f"bayes_beta{b:g}", v[0], d) for b, v in bayes.items()}}
    locked = {
        "constant_prediction_val_nll": base, "train_malignant_rate": d["train_rate"],
        "temperature": T, "calibrated_threshold": t_cal, "val_nll_calibrated": md.nll(y, p_cal),
        "bayes_main": f"bayes_beta{main_beta:g}", "bayes_fallback_triggered": len(runs) > 1,
        "epochs": {"deterministic": {"selected": det_ep, "run": len(det_log)},
                   **{f"bayes_beta{b:g}": {"selected": v[1], "run": len(v[2])} for b, v in bayes.items()}},
        "models": res, "checkpoints": ck}
    md.write_once(TRAIN_DIR / "locked_values.json", locked)
    plot_curves([("Deterministik", det_log, det_ep), *((f"Bayesçi, beta üst sınırı {b:g}", v[2], v[1]) for b, v in bayes.items())],
                base, TRAIN_DIR / "curves.png")
    print((TRAIN_DIR / "locked_values.json").read_text(encoding="utf-8"))
    print(pd.DataFrame(seeds).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
