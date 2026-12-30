"""Task 1 / Step A: filter CBIS-DDSM mass CSVs, check participant overlap, create splits.

Inputs : data/csv/mass_case_description_{train,test}_set.csv
Outputs: splits/split.csv, outputs/split_counts.csv, outputs/data_flow.csv,
         outputs/exclusions.csv, docs/notes.md (script output section)
Run    : venv\\Scripts\\python src\\prepare_labels.py
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
N_FOLDS = 5  # fold 0 -> validation (~20%)
VALID_DENSITY = {1, 2, 3, 4}

ROOT = Path(__file__).resolve().parents[1]
CSV_DIR = ROOT / "data" / "csv"
SPLITS_DIR = ROOT / "splits"
OUT_DIR = ROOT / "outputs"

SOURCES = {
    "train": ("mass_case_description_train_set.csv", "Mass-Training"),
    "test": ("mass_case_description_test_set.csv", "Mass-Test"),
}
ID_RE = re.compile(r"^(Mass-Training|Mass-Test)_(P_\d{5})_(LEFT|RIGHT)_(CC|MLO)$")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [re.sub(r"\s+", "_", c.strip().lower()) for c in df.columns]
    return df


def image_id_from_path(path: str) -> str:
    return str(path).strip().strip('"').replace("\\", "/").split("/")[0].strip()


def row_inconsistency(row: pd.Series, prefix: str) -> str | None:
    """Return a reason string if the image_id disagrees with the row's own columns."""
    m = ID_RE.match(row["image_id"])
    if m is None:
        return f"image_id format unexpected: {row['image_id']}"
    id_prefix, id_pid, id_side, id_view = m.groups()
    problems = []
    if id_prefix != prefix:
        problems.append(f"prefix {id_prefix} != {prefix}")
    if id_pid != str(row["patient_id"]).strip():
        problems.append(f"pid {id_pid} != patient_id {row['patient_id']}")
    if id_side != str(row["left_or_right_breast"]).strip().upper():
        problems.append(f"side {id_side} != {row['left_or_right_breast']}")
    if id_view != str(row["image_view"]).strip().upper():
        problems.append(f"view {id_view} != image_view {row['image_view']}")
    return "; ".join(problems) or None


def density_status(raw: pd.Series) -> tuple[str, int | None]:
    """Image-level density decision from all of its rows."""
    vals = raw.astype(str).str.strip()
    if (vals == "").all() or raw.isna().all():
        return "missing", None
    if raw.isna().any() or (vals == "").any():
        return "missing", None
    nums = pd.to_numeric(vals, errors="coerce")
    if nums.isna().any() or not set(nums.astype(float)).issubset({float(v) for v in VALID_DENSITY}):
        return "invalid", None
    uniq = sorted(set(nums.astype(int)))
    if len(uniq) > 1:
        return "conflicting", None
    return "ok", uniq[0]


def process_source(split_name: str) -> tuple[pd.DataFrame, list[dict], dict]:
    fname, prefix = SOURCES[split_name]
    df = normalize_columns(pd.read_csv(CSV_DIR / fname, dtype=str, keep_default_na=False, na_values=[""]))
    df["image_id"] = df["image_file_path"].map(image_id_from_path)

    flow = {"source": split_name, "raw_rows": len(df), "raw_images": df["image_id"].nunique()}

    # Pre-filter sanity: rows whose image_view disagrees with the folder suffix
    suffix = df["image_id"].str.extract(r"_(CC|MLO)$")[0]
    view_mismatch_all = int((suffix != df["image_view"].str.strip().str.upper()).sum())
    flow["raw_rows_view_vs_id_mismatch"] = view_mismatch_all

    cc = df[df["image_view"].str.strip().str.upper() == "CC"].copy()
    flow["cc_rows"] = len(cc)
    flow["cc_images"] = cc["image_id"].nunique()

    exclusions: list[dict] = []
    kept = []
    for image_id, g in cc.groupby("image_id", sort=True):
        reasons = [r for r in (row_inconsistency(row, prefix) for _, row in g.iterrows()) if r]
        pid_values = g["patient_id"].str.strip().unique()
        if reasons:
            exclusions.append({"source": split_name, "image_id": image_id,
                               "participant_id": "|".join(pid_values), "reason": "inconsistent",
                               "detail": " / ".join(sorted(set(reasons)))})
            continue
        status, dens = density_status(g["breast_density"])
        if status != "ok":
            exclusions.append({"source": split_name, "image_id": image_id,
                               "participant_id": pid_values[0], "reason": status,
                               "detail": f"values={list(g['breast_density'])}"})
            continue
        kept.append({
            "image_id": image_id,
            "participant_id": pid_values[0],
            "side": g["left_or_right_breast"].iloc[0].strip().upper(),
            "density": dens,
            "label": 0 if dens in (1, 2) else 1,
            "n_lesion_rows": len(g),
            "source": split_name,
        })
    out = pd.DataFrame(kept)
    for reason in ("inconsistent", "missing", "invalid", "conflicting"):
        flow[f"excluded_{reason}"] = sum(e["reason"] == reason for e in exclusions)
    flow["after_label_filter"] = len(out)
    return out, exclusions, flow


def update_notes_section(path: Path, name: str, body: str) -> None:
    """Replace only the <!-- BEGIN name --> ... <!-- END name --> block; keep everything else."""
    begin, end = f"<!-- BEGIN {name} (script output) -->", f"<!-- END {name} -->"
    block = f"{begin}\n## Script output: {name}\n\n{body}\n{end}"
    text = path.read_text(encoding="utf-8") if path.exists() else "# Data notes\n"
    if begin in text and end in text:
        pre, rest = text.split(begin, 1)
        post = rest.split(end, 1)[1]
        text = pre + block + post
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    path.write_text(text, encoding="utf-8")


def main() -> None:
    SPLITS_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(exist_ok=True)

    train, ex_train, flow_train = process_source("train")
    test, ex_test, flow_test = process_source("test")
    exclusions = ex_train + ex_test

    # Participant overlap between official train and test -> drop from train
    overlap = sorted(set(train["participant_id"]) & set(test["participant_id"]))
    dropped = train[train["participant_id"].isin(overlap)]
    for _, r in dropped.iterrows():
        exclusions.append({"source": "train", "image_id": r["image_id"], "participant_id": r["participant_id"],
                           "reason": "overlap", "detail": "participant also in official test set; removed from train"})
    train = train[~train["participant_id"].isin(overlap)].reset_index(drop=True)
    flow_train["excluded_overlap"] = len(dropped)
    flow_test["excluded_overlap"] = 0
    flow_train["final"] = len(train)
    flow_test["final"] = len(test)

    # Grouped, stratified validation split
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    _, val_idx = next(sgkf.split(train, train["label"], groups=train["participant_id"]))
    train["split"] = "train"
    train.loc[val_idx, "split"] = "val"
    test["split"] = "test"

    split = pd.concat([train, test], ignore_index=True)
    split["dicom_path"] = ""
    split = split[["image_id", "participant_id", "side", "density", "label", "split",
                   "source", "n_lesion_rows", "dicom_path"]]

    # ---------------- checks ----------------
    pid_splits = split.groupby("participant_id")["split"].nunique()
    assert (pid_splits == 1).all(), f"participants in >1 split: {list(pid_splits[pid_splits > 1].index)}"
    assert not (set(split.loc[split.split != "test", "participant_id"]) & set(split.loc[split.split == "test", "participant_id"]))
    assert split["image_id"].is_unique, "duplicate image_id"
    assert set(split["label"].unique()) <= {0, 1}
    assert split["image_id"].str.endswith("_CC").all()
    val_frac = (split.split == "val").sum() / (split.split != "test").sum()
    assert 0.15 <= val_frac <= 0.25, f"val fraction {val_frac:.3f}"
    for s in ("train", "val", "test"):
        assert split.loc[split.split == s, "label"].nunique() == 2, f"{s} missing a class"
    print("ALL CHECKS PASSED  (val fraction of official train = %.3f)" % val_frac)

    # ---------------- outputs ----------------
    split.to_csv(SPLITS_DIR / "split.csv", index=False)

    ex_df = pd.DataFrame(exclusions, columns=["source", "image_id", "participant_id", "reason", "detail"])
    ex_df.to_csv(OUT_DIR / "exclusions.csv", index=False)

    flow = pd.DataFrame([flow_train, flow_test])
    flow.to_csv(OUT_DIR / "data_flow.csv", index=False)

    rows = []
    for s in ("train", "val", "test"):
        d = split[split.split == s]
        for lab, name in ((0, "lower (1-2)"), (1, "higher (3-4)")):
            dd = d[d.label == lab]
            rows.append({"split": s, "class": name, "images": len(dd), "participants": dd.participant_id.nunique()})
        rows.append({"split": s, "class": "total", "images": len(d), "participants": d.participant_id.nunique()})
    counts = pd.DataFrame(rows)
    counts.to_csv(OUT_DIR / "split_counts.csv", index=False)

    mixed = split.groupby("participant_id")["label"].nunique()
    n_mixed = int((mixed > 1).sum())

    notes = [
        "# Data notes (generated by src/prepare_labels.py)",
        "",
        f"- Seed {SEED}, StratifiedGroupKFold(n_splits={N_FOLDS}), fold 0 = validation "
        f"({val_frac:.1%} of the cleaned official training set).",
        f"- Participant overlap between official train and test: {len(overlap)} participant(s); "
        f"{len(dropped)} train image(s) removed. The official test set was not changed.",
    ]
    if overlap:
        notes.append(f"  - Removed participant IDs: {', '.join(overlap)}")
    notes += [
        f"- Participants whose two breasts have different labels: {n_mixed} "
        "(so per-class participant counts can add up to more than the total).",
        "- Exclusions by reason: " + (", ".join(f"{k}={v}" for k, v in ex_df.reason.value_counts().items()) or "none"),
        "",
    ]
    update_notes_section(ROOT / "docs" / "notes.md", "prepare_labels", "\n".join(notes[2:]).rstrip())

    pd.set_option("display.width", 200)
    print("\n=== DATA FLOW ===")
    print(flow.T.to_string(header=False))
    print("\n=== SPLIT COUNTS ===")
    print(counts.to_string(index=False))
    print("\n=== EXCLUSIONS ===")
    print(ex_df.reason.value_counts().to_string() if len(ex_df) else "none")
    print(f"\nOverlap participants: {len(overlap)} {overlap}")


if __name__ == "__main__":
    main()
