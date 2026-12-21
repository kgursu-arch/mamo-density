r"""Stage A1: lesion label table + patient-level split -> splits/mass/split.csv (LOCKED_RULES sections 1-2).

Run: venv\Scripts\python src\mass\mass_labels.py
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from mass_common import CROPS_MANIFEST, CSV_DIR, OUT_DIR, SEED, SPLIT_CSV

LABELS = {"MALIGNANT": 1, "BENIGN": 0, "BENIGN_WITHOUT_CALLBACK": 0}
SOURCES = {"train": "mass_case_description_train_set.csv", "test": "mass_case_description_test_set.csv"}
# (lesions, malignant, patients)
EXPECTED = {"train": (425, 207, 388), "val": (92, 45, 78), "cal": (90, 44, 84), "test": (177, 67, 162)}


def lesion_table(csv: pd.DataFrame, official: str) -> pd.DataFrame:
    """CC rows of an official CSV, one row per annotated mass, in CSV order."""
    df = csv.copy()
    df.columns = [re.sub(r"\s+", "_", c.strip().lower()) for c in df.columns]
    df["csv_order"] = np.arange(len(df))
    df = df[df["image_view"].str.strip().str.upper() == "CC"].reset_index(drop=True)
    unknown = set(df["pathology"]) - set(LABELS)
    if unknown:
        raise ValueError(f"unknown pathology values: {unknown}")
    if not df["breast_density"].isin([1, 2, 3, 4]).all():
        raise ValueError("breast_density outside 1-4")
    image_id = df["image_file_path"].str.strip().str.replace("\\", "/", regex=False).str.split("/").str[0]
    out = pd.DataFrame({
        "key": image_id + "_" + df["abnormality_id"].astype(str),
        "official": official,
        "patient_id": df["patient_id"].str.strip(),
        "side": df["left_or_right_breast"],
        "abnormality_id": df["abnormality_id"],
        "pathology": df["pathology"],
        "label": df["pathology"].map(LABELS),
        "density": df["breast_density"],
        "density_group": np.where(df["breast_density"] <= 2, "low", "high"),
        "subtlety": df["subtlety"],
        "csv_order": df["csv_order"],
    })
    if out["key"].duplicated().any():
        raise ValueError("duplicate lesion keys")
    return out


def assign_split(train: pd.DataFrame) -> np.ndarray:
    """20 patient-disjoint folds: 0-2 val, 3-5 cal, 6-19 train."""
    fold = np.full(len(train), -1)
    kf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
    for i, (_, idx) in enumerate(kf.split(train, train["label"], train["patient_id"])):
        fold[idx] = i
    assert (fold >= 0).all()
    return np.select([fold < 3, fold < 6], ["val", "cal"], "train")


def first_per_patient(df: pd.DataFrame) -> pd.Series:
    """True for each patient's smallest abnormality id; ties -> CSV order."""
    order = df.sort_values(["official", "patient_id", "abnormality_id", "csv_order"])
    first = order.drop_duplicates(["official", "patient_id"]).index
    return pd.Series(df.index.isin(first), index=df.index)


def counts(df: pd.DataFrame) -> dict:
    return {s: (len(g), int(g.label.sum()), g.patient_id.nunique()) for s, g in df.groupby("split")}


def build() -> pd.DataFrame:
    train, test = (lesion_table(pd.read_csv(CSV_DIR / f), s) for s, f in SOURCES.items())
    train["split"], test["split"] = assign_split(train), "test"
    df = pd.concat([train, test], ignore_index=True)
    df["one_per_patient"] = first_per_patient(df)
    if (df.groupby("patient_id")["split"].nunique() > 1).any():
        raise ValueError("patient appears in more than one split")
    if counts(df) != EXPECTED:
        raise ValueError(f"counts {counts(df)} != LOCKED_RULES {EXPECTED}")
    man = pd.read_csv(CROPS_MANIFEST).set_index("key")
    if set(man.index) != set(df["key"]) or not (man.loc[df["key"], "pathology"].values == df["pathology"].values).all():
        raise ValueError("label table and crops_manifest.csv disagree")
    df["crop_path"] = man.loc[df["key"], "local_path"].values
    return df


def main() -> None:
    df = build()
    if SPLIT_CSV.exists():
        if not pd.read_csv(SPLIT_CSV).equals(df):
            raise SystemExit("split.csv exists and differs; refusing to overwrite")
        print("split.csv already exists and is identical")
    else:
        SPLIT_CSV.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(SPLIT_CSV, index=False)
    rows = []
    for s in EXPECTED:
        for unit, g in (("all_lesions", df[df.split == s]), ("one_per_patient", df[(df.split == s) & df.one_per_patient])):
            for d, q in (("all", g), ("low", g[g.density_group == "low"]), ("high", g[g.density_group == "high"])):
                rows.append({"split": s, "unit": unit, "density_group": d, "lesions": len(q),
                             "malignant": int(q.label.sum()), "patients": q.patient_id.nunique()})
    t = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT_DIR / "split_counts.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
