"""Task 2 stage 2 measures (LOCKED_RULES sections 7 and 8). Pure functions on a prediction table; no file access."""
from __future__ import annotations

import numpy as np
import pandas as pd

from mass_decision import n_review, select_review
from mass_task1_analysis import (GROUPS, N_BOOT, N_RANDOM, auroc, bootstrap_rows, interval, performance, random_ranks,
                                 random_review, ratio, review_stats, spearman)

CONDITIONS = ("clean", "blur2")
METHODS = ("deterministic", "mc_dropout", "bayes")  # compared methods, raw probability
MODELS = (*METHODS, "deterministic_calibrated")      # extra row of the main table
UNCERTAINTIES = ("entropy", "threshold_distance", "std")
CONFORMAL = ("deterministic", "mc_dropout")          # primary, secondary
FRACTION = 0.2
MEASURES = ("auroc", "balanced_accuracy", "sensitivity", "specificity", "error_rate", "brier")
PAIRS = (("mc_dropout", "deterministic"), ("bayes", "deterministic"), ("bayes", "mc_dropout"))
SETS = ("{benign}", "{malign}", "{benign, malign}", "{}")


def entropy(p) -> np.ndarray:
    """Binary entropy in nats (maximum ln 2)."""
    p = np.asarray(p, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -(np.where(p > 0, p * np.log(p), 0.0) + np.where(p < 1, (1 - p) * np.log1p(-p), 0.0))


def conformal_sets(p, q: float) -> tuple:
    """(benign in set, malignant in set): a class enters when 1 - p(class) <= q."""
    p = np.asarray(p, float)
    return p <= q, 1 - p <= q


def measures(y, p, d) -> dict:
    return {**performance(y, p, d), "brier": ratio(((np.asarray(p) - np.asarray(y)) ** 2).sum(), len(y))}


def available(model: str) -> tuple:
    return UNCERTAINTIES if model in ("mc_dropout", "bayes") else UNCERTAINTIES[:2]


def conformal_row(has_b, has_m, y) -> dict:
    cov = np.where(y, has_m, has_b)
    return {"covered": int(cov.sum()), "coverage": ratio(cov.sum(), len(y)),
            "mean_set_size": ratio(has_b.sum() + has_m.sum(), len(y)),
            "only_benign": int((has_b & ~has_m).sum()), "only_malignant": int((~has_b & has_m).sum()),
            "both": int((has_b & has_m).sum()), "empty": int((~has_b & ~has_m).sum())}


def split_table(pred: pd.DataFrame) -> dict:
    """{(condition, model): frame}, all in the same row order (sorted key)."""
    t = {k: g.sort_values("key").reset_index(drop=True) for k, g in pred.groupby(["condition", "model"])}
    if set(t) != {(c, m) for c in CONDITIONS for m in MODELS}:
        raise ValueError(f"tables {sorted(t)}")
    base = t["clean", "deterministic"]
    if base.patient_id.duplicated().any():
        raise ValueError("more than one crop per patient")
    for g in t.values():
        if not g[["key", "patient_id", "label"]].equals(base[["key", "patient_id", "label"]]):
            raise ValueError("tables do not contain the same lesions")
    return t


def analyze(pred: pd.DataFrame, q: dict, n_boot: int = N_BOOT, n_random: int = N_RANDOM) -> dict:
    t = split_table(pred)
    base = t["clean", "deterministic"]
    y, keys, n = base.label.values.astype(bool), base.key.values, len(base)
    grp = {g: np.ones(n, bool) if g == "all" else (base.density_group == g).values for g in GROUPS}
    p = {k: g.p.values for k, g in t.items()}
    dec = {k: g.decision.values.astype(bool) for k, g in t.items()}
    err = {k: d != y for k, d in dec.items()}
    fn = {k: y & ~d for k, d in dec.items()}
    unc = {(*k, u): g[u].values for k, g in t.items() for u in available(k[1])}
    sets = {(c, m): conformal_sets(p[c, m], q[m]) for c in CONDITIONS for m in CONFORMAL}

    # --- bootstrap: same resamples everywhere, so all differences are paired; review re-selected each time ---
    boot: dict = {}
    for r in bootstrap_rows(base.patient_id, n_boot):
        for k in t:
            for g in GROUPS:
                i = r[grp[g][r]]
                for name, v in measures(y[i], p[k][i], dec[k][i]).items():
                    if name in MEASURES:
                        boot.setdefault(("m", *k, g, name), []).append(v)
            for u in available(k[1]):
                rev = select_review(unc[(*k, u)][r], keys[r], FRACTION)
                for g in GROUPS:
                    m = grp[g][r]
                    kept = review_stats(err[k][r[m]], fn[k][r[m]], rev[m])["kept_error_rate"]
                    boot.setdefault(("kept", *k, u, g), []).append(kept)
                boot.setdefault(("ea", *k, u), []).append(auroc(err[k][r], unc[(*k, u)][r]))
        for k, (b, a) in sets.items():
            for g in GROUPS:
                i = r[grp[g][r]]
                s = conformal_row(b[i], a[i], y[i])
                for name in ("coverage", "mean_set_size"):
                    boot.setdefault(("cf", *k, g, name), []).append(s[name])
    boot = {k: np.asarray(v, float) for k, v in boot.items()}

    head = {g: {"density_group": g, "n": int(grp[g].sum()), "malignant": int(y[grp[g]].sum())} for g in GROUPS}
    ranks, k_rev = random_ranks(n, n_random), n_review(n, FRACTION)
    point = {(*k, g): measures(y[grp[g]], p[k][grp[g]], dec[k][grp[g]]) for k in t for g in GROUPS}

    def with_ci(name, value, sample):
        lo, hi, _ = interval(sample)
        return {name: value, f"{name}_lo": lo, f"{name}_hi": hi}

    def difference(a, b, sample):
        lo, hi, _ = interval(sample)
        return {"difference": a - b, "lo": lo, "hi": hi, "difference_shown": bool(lo > 0 or hi < 0)}

    perf, review, kept_point, ea_point = [], [], {}, {}
    for c in CONDITIONS:
        for m in MODELS:
            k = (c, m)
            for g in GROUPS:
                row = {"condition": c, "model": m, **head[g], **point[(*k, g)]}
                for name in MEASURES:
                    row |= with_ci(name, row[name], boot[("m", *k, g, name)])
                row["auroc_bootstrap_valid"] = interval(boot[("m", *k, g, "auroc")])[2]
                perf.append(row)
            if m not in METHODS:
                continue
            for u in available(m):
                rev = select_review(unc[(*k, u)], keys, FRACTION)
                ea_point[(*k, u)] = auroc(err[k], unc[(*k, u)])
                for g in GROUPS:
                    q_ = grp[g]
                    s = {**review_stats(err[k][q_], fn[k][q_], rev[q_]), **random_review(err[k], fn[k], ranks, k_rev, q_)}
                    all_err = point[(*k, g)]["error_rate"]
                    kept_point[(*k, u, g)] = s["kept_error_rate"]
                    row = {"condition": c, "model": m, "uncertainty": u, **head[g],
                           "primary": c == "clean" and u == "entropy" and g == "all",
                           "error_rate_without_review": all_err, "missed_without_review": point[(*k, g)]["fn"], **s,
                           **with_ci("kept_error_rate", s["kept_error_rate"], boot[("kept", *k, u, g)]),
                           **with_ci("error_reduction", all_err - s["kept_error_rate"],
                                     boot[("m", *k, g, "error_rate")] - boot[("kept", *k, u, g)]),
                           "below_random_range": bool(s["kept_error_rate"] < s["random_error_lo"])}
                    if g == "all":
                        row |= with_ci("error_detection_auroc", ea_point[(*k, u)], boot[("ea", *k, u)])
                    review.append(row)

    blur, method = [], []
    for m in MODELS:
        for g in GROUPS:
            for name in MEASURES:
                a, b = point["blur2", m, g][name], point["clean", m, g][name]
                blur.append({"model": m, **head[g], "measure": name, "clean": b, "blur2": a,
                             **difference(a, b, boot["m", "blur2", m, g, name] - boot["m", "clean", m, g, name])})
    for c in CONDITIONS:
        for a, b in PAIRS:
            rows = [(x, point[c, a, "all"][x], point[c, b, "all"][x], ("m", c, a, "all", x), ("m", c, b, "all", x))
                    for x in MEASURES]
            rows.append(("kept_error_rate_entropy20", kept_point[c, a, "entropy", "all"], kept_point[c, b, "entropy", "all"],
                         ("kept", c, a, "entropy", "all"), ("kept", c, b, "entropy", "all")))
            rows.append(("error_detection_auroc_entropy", ea_point[c, a, "entropy"], ea_point[c, b, "entropy"],
                         ("ea", c, a, "entropy"), ("ea", c, b, "entropy")))
            for x, va, vb, ka, kb in rows:
                method.append({"condition": c, "model_a": a, "model_b": b, "measure": x, "a": va, "b": vb,
                               **difference(va, vb, boot[ka] - boot[kb])})

    conf, conf_diff = [], []
    for m in CONFORMAL:
        for g in GROUPS:
            now = {}
            for c in CONDITIONS:
                i = grp[g]
                now[c] = conformal_row(sets[c, m][0][i], sets[c, m][1][i], y[i])
                row = {"condition": c, "model": m, "primary": m == CONFORMAL[0], "q": q[m], **head[g], **now[c]}
                for name in ("coverage", "mean_set_size"):
                    row |= with_ci(name, row[name], boot["cf", c, m, g, name])
                conf.append(row)
            for name in ("coverage", "mean_set_size"):
                conf_diff.append({"model": m, **head[g], "measure": name, "clean": now["clean"][name],
                                  "blur2": now["blur2"][name], **difference(
                                      now["blur2"][name], now["clean"][name],
                                      boot["cf", "blur2", m, g, name] - boot["cf", "clean", m, g, name])})

    corr = [{"condition": c, "model_a": a, "model_b": b,
             "spearman_entropy": spearman(unc[c, a, "entropy"], unc[c, b, "entropy"])} for c in CONDITIONS for a, b in PAIRS]
    return {"performance": pd.DataFrame(perf), "review": pd.DataFrame(review), "blur_differences": pd.DataFrame(blur),
            "method_differences": pd.DataFrame(method), "conformal": pd.DataFrame(conf),
            "conformal_differences": pd.DataFrame(conf_diff), "entropy_correlation": pd.DataFrame(corr),
            "examples": examples(t, q)}


def set_names(p, q: float) -> np.ndarray:
    b, m = conformal_sets(p, q)
    return np.select([b & ~m, ~b & m, b & m], SETS[:3], SETS[3])


def examples(t: dict, q: dict) -> pd.DataFrame:
    """The three report examples; a row without a key means that no such case was observed."""
    cols = ["key", "patient_id", "label", "density_group", "subtlety"]
    qd = q["deterministic"]
    out = []
    for name, reviewed in (("a_error_caught_by_review", True), ("b_confident_error", False)):
        row = {"example": name}
        for m in METHODS:
            g = t["clean", m]
            e = g[(g.decision != g.label) & ((g.review_entropy_20 == 1) if reviewed else True)]
            if len(e):
                r = e.sort_values(["entropy", "key"], ascending=[not reviewed, True]).iloc[0]
                row |= {"model": m, **r[cols].to_dict(), "p_clean": r.p, "entropy_clean": r.entropy,
                        "decision_clean": r.decision, "review_entropy_20": r.review_entropy_20}
                break
        out.append(row)
    a, b = t["clean", "deterministic"], t["blur2", "deterministic"]
    f = a[cols].assign(p_clean=a.p, p_blur2=b.p, entropy_clean=a.entropy, decision_clean=a.decision,
                       set_clean=set_names(a.p, qd), set_blur2=set_names(b.p, qd))
    f["abs_change"] = (f.p_blur2 - f.p_clean).abs()
    f = f[f.set_clean != f.set_blur2].sort_values(["abs_change", "key"], ascending=[False, True])
    out.append({"example": "c_conformal_set_changed", "cases_with_changed_set": len(f),
                **({"model": "deterministic", **f.iloc[0].to_dict()} if len(f) else {})})
    return pd.DataFrame(out)
