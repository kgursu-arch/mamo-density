"""Task 1 measures (LOCKED_RULES sections 6 and 8). Pure functions on a prediction table; no file access."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from mass_common import CONDITIONS, SEED
from mass_decision import n_review, select_review

GROUPS = ("all", "low", "high")
FRACTIONS = (0.1, 0.2)
CURVE = tuple(round(0.05 * i, 2) for i in range(11))
N_RANDOM, N_BOOT = 1000, 2000
HIGH_CONF_CONDITIONS, HIGH_CONF_N = ("clean", "blur2", "res56"), 5
MEASURES = ("auroc", "balanced_accuracy", "sensitivity", "specificity", "error_rate")


# ---------- basic measures ----------
def ratio(a, b) -> float:
    return float(a) / float(b) if b else float("nan")


def auroc(y, s) -> float:
    """Rank-based AUROC; NaN when only one class is present."""
    y = np.asarray(y, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if not n1 or not n0:
        return float("nan")
    return float((rankdata(s)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def spearman(a, b) -> float:
    a, b = rankdata(a), rankdata(b)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else float("nan")


def performance(y, p, d) -> dict:
    y, d = np.asarray(y, bool), np.asarray(d, bool)
    tp, fn, tn, fp = int((y & d).sum()), int((y & ~d).sum()), int((~y & ~d).sum()), int((~y & d).sum())
    sens, spec = ratio(tp, tp + fn), ratio(tn, tn + fp)
    return {"auroc": auroc(y, p), "balanced_accuracy": (sens + spec) / 2, "sensitivity": sens, "specificity": spec,
            "error_rate": ratio(fn + fp, len(y)), "tp": tp, "fn": fn, "tn": tn, "fp": fp}


def review_stats(err, fn, rev) -> dict:
    """Reviewed cases are removed, not counted as correct."""
    kept = ~rev
    return {"reviewed": int(rev.sum()), "decided_rate": ratio(kept.sum(), len(rev)),
            "kept_errors": int((err & kept).sum()), "kept_error_rate": ratio((err & kept).sum(), kept.sum()),
            "missed_malignant": int((fn & kept).sum()), "reviewed_that_are_errors": int((err & rev).sum()),
            "reviewed_error_share": ratio((err & rev).sum(), rev.sum())}


# ---------- random review ----------
def random_ranks(n: int, repeats: int = N_RANDOM, seed: int = SEED) -> np.ndarray:
    """(repeats, n) random orders; reviewing k cases at random = ranks < k."""
    return np.random.default_rng(seed).random((repeats, n)).argsort(1).argsort(1)


def random_review(err, fn, ranks, k: int, group) -> dict:
    kept = (ranks >= k) & group
    with np.errstate(invalid="ignore"):
        rate = (kept & err).sum(1) / kept.sum(1)
    miss = (kept & fn).sum(1)
    out = {}
    for name, v in (("random_error", rate), ("random_missed", miss)):
        out |= {f"{name}_mean": float(np.nanmean(v)), f"{name}_lo": float(np.nanpercentile(v, 2.5)),
                f"{name}_hi": float(np.nanpercentile(v, 97.5))}
    return out


# ---------- patient bootstrap ----------
def bootstrap_rows(patients, repeats: int = N_BOOT, seed: int = SEED) -> list:
    """Row indices of each resample: patients drawn with replacement, all their lesions kept together."""
    codes, uniq = pd.factorize(np.asarray(patients))
    rows = [np.flatnonzero(codes == i) for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    return [np.concatenate([rows[i] for i in rng.integers(0, len(uniq), len(uniq))]) for _ in range(repeats)]


def interval(values) -> tuple:
    """(2.5%, 97.5%, number of usable resamples)"""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), len(v)) if len(v) else (np.nan, np.nan, 0)


# ---------- full analysis ----------
def widen(pred: pd.DataFrame) -> dict:
    """Per-condition frames sharing one row order (sorted key)."""
    c = {k: g.sort_values("key").reset_index(drop=True) for k, g in pred.groupby("condition")}
    if set(c) != set(CONDITIONS):
        raise ValueError(f"conditions {sorted(c)}")
    cols = ["key", "patient_id", "label"]
    for g in c.values():
        if not g[cols].equals(c["clean"][cols]) or g.key.duplicated().any():
            raise ValueError("conditions do not contain the same lesions")
    return c


def run_bootstrap(base, y, keys, grp, p, dec, unc, err, fn, n_boot: int) -> dict:
    """Same resamples for every condition, so differences are paired. Review is re-selected in each resample."""
    boot: dict = {}
    subtlety = base.subtlety.values

    def add(key, value):
        boot.setdefault(key, []).append(value)

    for r in bootstrap_rows(base.patient_id, n_boot):
        clean = {}
        for c in CONDITIONS:
            rev = {f: select_review(unc[c][r], keys[r], f) for f in FRACTIONS}
            for g in GROUPS:
                m = grp[g][r]
                i = r[m]
                now = performance(y[i], p[c][i], dec[c][i])
                if c == "clean":
                    clean[g] = now
                for k in MEASURES:
                    add(("perf", c, g, k), now[k])
                    add(("diff", c, g, k), now[k] - clean[g][k])
                for f in FRACTIONS:
                    kept = review_stats(err[c][i], fn[c][i], rev[f][m])["kept_error_rate"]
                    add(("kept", c, g, f), kept)
                    add(("gain", c, g, f), now["error_rate"] - kept)
            add(("err_auroc", c), auroc(err[c][r], unc[c][r]))
            add(("subtlety", c), spearman(unc[c][r], subtlety[r]))
    return boot


def analyze(pred: pd.DataFrame, n_boot: int = N_BOOT, n_random: int = N_RANDOM) -> dict:
    cond = widen(pred)
    base = cond["clean"]
    y, keys, n = base.label.values.astype(bool), base.key.values, len(base)
    grp = {g: np.ones(n, bool) if g == "all" else (base.density_group == g).values for g in GROUPS}
    p = {c: cond[c].p_raw.values for c in CONDITIONS}
    dec = {c: cond[c].decision.values.astype(bool) for c in CONDITIONS}
    unc = {c: cond[c].uncertainty.values for c in CONDITIONS}
    err = {c: dec[c] != y for c in CONDITIONS}
    fn = {c: y & ~dec[c] for c in CONDITIONS}
    boot = run_bootstrap(base, y, keys, grp, p, dec, unc, err, fn, n_boot)
    ranks = random_ranks(n, n_random)

    perf_rows, diff_rows, flip_rows, rev_rows, curve_rows, hard_rows, sub_rows = [], [], [], [], [], [], []
    for c in CONDITIONS:
        for g in GROUPS:
            m = grp[g]
            t, a, b = y[m], dec["clean"][m], dec[c][m]
            head = {"condition": c, "density_group": g, "n": int(m.sum()), "malignant": int(t.sum())}
            now, ref = performance(t, p[c][m], b), performance(t, p["clean"][m], a)
            row = {**head, **now}
            for k in MEASURES:
                row[f"{k}_lo"], row[f"{k}_hi"], valid = interval(boot["perf", c, g, k])
                if k == "auroc":
                    row["auroc_bootstrap_valid"] = valid
            perf_rows.append(row)
            if c != "clean":
                for k in MEASURES:
                    lo, hi, _ = interval(boot["diff", c, g, k])
                    diff_rows.append({**head, "measure": k, "clean": ref[k], "degraded": now[k],
                                      "difference": now[k] - ref[k], "lo": lo, "hi": hi,
                                      "difference_shown": bool(lo > 0 or hi < 0)})
                flip_rows.append({**head, "clean_tp": int((t & a).sum()), "tp_to_fn": int((t & a & ~b).sum()),
                                  "clean_fn": int((t & ~a).sum()), "fn_to_tp": int((t & ~a & b).sum()),
                                  "clean_tn": int((~t & ~a).sum()), "tn_to_fp": int((~t & ~a & b).sum()),
                                  "clean_fp": int((~t & a).sum()), "fp_to_tn": int((~t & a & ~b).sum())})
            for f in FRACTIONS:
                rev = select_review(unc[c], keys, f)  # one selection on all lesions; groups are a breakdown of it
                s = {**review_stats(err[c][m], fn[c][m], rev[m]),
                     **random_review(err[c], fn[c], ranks, n_review(n, f), m)}
                lo, hi, _ = interval(boot["kept", c, g, f])
                glo, ghi, _ = interval(boot["gain", c, g, f])
                rev_rows.append({**head, "fraction": f, "primary": c == "clean" and g == "all" and f == 0.2,
                                 "error_rate_without_review": now["error_rate"], "missed_without_review": now["fn"], **s,
                                 "kept_error_lo": lo, "kept_error_hi": hi,
                                 "error_reduction": now["error_rate"] - s["kept_error_rate"],
                                 "error_reduction_lo": glo, "error_reduction_hi": ghi,
                                 "below_random_range": bool(s["kept_error_rate"] < s["random_error_lo"])})
        for f in CURVE:
            rev = select_review(unc[c], keys, f)
            curve_rows.append({"condition": c, "fraction": f, **review_stats(err[c], fn[c], rev),
                               **random_review(err[c], fn[c], ranks, n_review(n, f), grp["all"])})
        lo, hi, valid = interval(boot["err_auroc", c])
        slo, shi, _ = interval(boot["subtlety", c])
        hard_rows.append({"condition": c, "errors": int(err[c].sum()), "uncertainty_error_auroc": auroc(err[c], unc[c]),
                          "auroc_lo": lo, "auroc_hi": hi, "bootstrap_valid": valid,
                          "spearman_uncertainty_subtlety": spearman(unc[c], base.subtlety.values),
                          "spearman_lo": slo, "spearman_hi": shi})
        for s in sorted(base.subtlety.unique()):
            q = (base.subtlety == s).values
            sub_rows.append({"condition": c, "subtlety": int(s), "n": int(q.sum()), "malignant": int((y & q).sum()),
                             "errors": int(err[c][q].sum()), "error_rate": ratio(err[c][q].sum(), q.sum()),
                             "mean_uncertainty": float(unc[c][q].mean())})

    high = []
    for c in HIGH_CONF_CONDITIONS:
        f = cond[c][err[c]].sort_values(["uncertainty", "key"]).head(HIGH_CONF_N)
        high.append(f.assign(rank=range(1, len(f) + 1), error_type=np.where(f.label == 1, "FN", "FP")))
    return {"performance": pd.DataFrame(perf_rows), "paired_differences": pd.DataFrame(diff_rows),
            "flips": pd.DataFrame(flip_rows), "review": pd.DataFrame(rev_rows), "review_curve": pd.DataFrame(curve_rows),
            "hard_cases": pd.DataFrame(hard_rows), "subtlety": pd.DataFrame(sub_rows),
            "high_confidence_errors": pd.concat(high, ignore_index=True)}
