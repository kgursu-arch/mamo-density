"""Threshold, temperature, review selection and write-once output (LOCKED_RULES sections 5, 6, 9)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from mass_models import sigmoid

T_RANGE = (0.05, 20.0)


def logit(p):
    p = np.asarray(p, dtype=np.float64)
    return np.log(p) - np.log1p(-p)


def nll(y, p) -> float:
    y, p = np.asarray(y), np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    return float(-(y * np.log(p) + (1 - y) * np.log1p(-p)).mean())


def balanced_accuracy(y, pred) -> float:
    y, pred = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    return float((pred[y].mean() + (~pred[~y]).mean()) / 2)


def choose_threshold(y, p) -> float:
    """Midpoint with best balanced accuracy; ties -> closest to 0.5, then smaller. Malignant if p >= t."""
    y, u = np.asarray(y).astype(bool), np.unique(p)
    mids = (u[:-1] + u[1:]) / 2
    n1, n0 = int(y.sum()), int((~y).sum())
    # integer score proportional to balanced accuracy, so ties are exact
    score = [int((p[y] >= t).sum()) * n0 + int((p[~y] < t).sum()) * n1 for t in mids]
    best = mids[np.array(score) == max(score)]
    return float(min(best, key=lambda t: (abs(t - 0.5), t)))


def fit_temperature(y, z) -> float:
    r = minimize_scalar(lambda a: nll(y, sigmoid(np.asarray(z) / math.exp(a))),
                        bounds=tuple(map(math.log, T_RANGE)), method="bounded", options={"xatol": 1e-8})
    return float(math.exp(r.x))


def calibrated_threshold(t: float, temperature: float) -> float:
    return float(sigmoid(logit(t) / temperature))


def n_review(n: int, fraction: float) -> int:
    return math.floor(n * fraction + 0.5)


def select_review(uncertainty, keys, fraction: float) -> np.ndarray:
    """Boolean mask of the most uncertain cases; ties broken by key order."""
    order = np.lexsort((np.asarray(keys), -np.asarray(uncertainty, dtype=np.float64)))
    mask = np.zeros(len(order), bool)
    mask[order[:n_review(len(order), fraction)]] = True
    return mask


def refuse_existing(*paths: Path) -> None:
    found = [str(p) for p in paths if Path(p).exists()]
    if found:
        raise FileExistsError(f"refusing to overwrite: {found}")


def write_once(path: Path, data) -> None:
    """DataFrame -> CSV, dict -> JSON. Fails if the file already exists."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = data.to_csv(index=False, lineterminator="\n") if isinstance(data, pd.DataFrame) else \
        json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)
