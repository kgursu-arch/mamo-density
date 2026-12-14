"""Download CBIS-DDSM Mass CC lesion crops (grayscale crop, NOT the ROI mask) from NCI Imaging Data Commons.

Why not just filter on SeriesDescription == "cropped images": in IDC every CC mass is stored in one of
three layouts (counted 2026-12-14, IDC v25):
  ayri_seri         two series, "cropped images" (1 file = crop) + "ROI mask images" (1 file = mask)
  tek_seri_cropped  one series labelled "cropped images" holding 2 files (crop + mask)
  tek_seri_roi      one series labelled "ROI mask images" holding 2 files (crop + mask)
Filtering on the label misses every tek_seri_roi crop; downloading whole series also downloads masks.

Selection rule (fixed, applied before any pixel is read):
  ayri_seri -> the single file of the "cropped images" series
  tek_seri_* -> the smaller of the two files (crops are small; masks are full-mammogram size)
Verification (the real check, on pixels): a selected file fails if it looks like a mask (<= 2 distinct
pixel values, e.g. only 0/255) or has the exact rows x cols of that image's full mammogram
(outputs/preprocess_log.csv). Only for a failed file, every file of that lesion's series is downloaded
to a temp folder and the one that passes both checks is kept; the case is logged (fallback=True).
Masks downloaded in a fallback are deleted with the temp folder. No other change to the rule.

Inputs : data/csv/mass_case_description_{train,test}_set.csv, outputs/preprocess_log.csv
Outputs: <out>/Mass-Training/<key>.dcm, <out>/Mass-Test/<key>.dcm, <out>/manifest.csv,
         outputs/crops_manifest.csv (same table, repo copy), outputs/qc/ (git-ignored previews),
         docs/notes.md auto section "download_crops"
         key = <image folder>_<abnormality id>, e.g. Mass-Training_P_00001_LEFT_CC_1
Run    : venv\\Scripts\\python src\\download_crops.py --out C:\\cbis-ddsm-raw\\idc_mass_cc_crops
Re-runnable: files already present with the expected byte size are not downloaded again.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_labels import CSV_DIR, SOURCES, image_id_from_path, update_notes_section  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
QC_DIR = OUT_DIR / "qc"
PREPROCESS_LOG = OUT_DIR / "preprocess_log.csv"

COLLECTION = "cbis_ddsm"
ENDPOINT = "https://s3.amazonaws.com"
CROP_DESC = "cropped images"
MASK_DESC = "ROI mask images"
LAYOUTS = ("ayri_seri", "tek_seri_cropped", "tek_seri_roi")
SUBDIR = {"train": "Mass-Training", "test": "Mass-Test"}
SEED = 42
THREADS = 8


# ---------------------------------------------------------------- pure logic (unit-tested)
def load_cc_keys(csv_dir: Path = CSV_DIR) -> pd.DataFrame:
    """One row per CC mass lesion in the official CSVs."""
    rows = []
    for split, (fname, _prefix) in SOURCES.items():
        df = pd.read_csv(csv_dir / fname, dtype=str, keep_default_na=False)
        cc = df[df["image view"].str.strip().str.upper() == "CC"]
        for _, r in cc.iterrows():
            image_id = image_id_from_path(r["image file path"])
            abn = str(r["abnormality id"]).strip()
            rows.append({"key": f"{image_id}_{abn}", "split": split, "image_id": image_id,
                         "patient_id": r["patient_id"].strip(), "abnormality_id": int(abn),
                         "pathology": r["pathology"].strip()})
    out = pd.DataFrame(rows)
    assert out["key"].is_unique, "duplicate lesion key in CSVs"
    return out


def classify_layout(series: pd.DataFrame) -> str:
    """series: the IDC index rows (SeriesDescription, instanceCount) of ONE lesion."""
    descs = sorted(series["SeriesDescription"])
    counts = list(series["instanceCount"].astype(int))
    if len(series) == 2 and descs == sorted([CROP_DESC, MASK_DESC]) and counts == [1, 1]:
        return "ayri_seri"
    if len(series) == 1 and counts == [2]:
        if descs[0] == CROP_DESC:
            return "tek_seri_cropped"
        if descs[0] == MASK_DESC:
            return "tek_seri_roi"
    raise ValueError(f"unexpected series layout: {list(zip(descs, counts))}")


def select_object(layout: str, objects: dict[str, list[tuple[int, str]]], desc: dict[str, str]) -> tuple[str, int, str]:
    """Selection rule. objects: series_uid -> [(bytes, url)]; desc: series_uid -> SeriesDescription.
    Returns (series_uid, bytes, url)."""
    if layout == "ayri_seri":
        (uid,) = [u for u, d in desc.items() if d == CROP_DESC]
        assert len(objects[uid]) == 1, f"crop series {uid} has {len(objects[uid])} files"
        size, url = objects[uid][0]
        return uid, size, url
    if layout in ("tek_seri_cropped", "tek_seri_roi"):
        (uid,) = list(objects)
        assert len(objects[uid]) == 2, f"series {uid} has {len(objects[uid])} files"
        size, url = min(objects[uid])
        return uid, size, url
    raise ValueError(layout)


def pixel_flags(arr: np.ndarray, full_shape: tuple[int, int]) -> tuple[bool, bool]:
    """(looks_like_mask, is_full_mammogram_size)."""
    return int(np.unique(arr).size) <= 2, tuple(arr.shape) == tuple(full_shape)


# ---------------------------------------------------------------- IO helpers
def s5(s5cmd: str, *args: str) -> str:
    p = subprocess.run([s5cmd, "--no-sign-request", "--endpoint-url", ENDPOINT, *args],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"s5cmd {' '.join(args)} failed: {p.stderr.strip()[:300]}")
    return p.stdout


def list_series(s5cmd: str, series_url: str) -> list[tuple[int, str]]:
    base = series_url.rstrip("*").rstrip("/")
    out = []
    for line in s5(s5cmd, "ls", f"{base}/*").strip().splitlines():
        parts = line.split()
        out.append((int(parts[-2]), f"{base}/{parts[-1]}"))
    return sorted(out)


def fetch(s5cmd: str, url: str, dest: Path) -> None:
    tmp = dest.with_name(dest.name + ".part")
    s5(s5cmd, "cp", url, str(tmp))
    tmp.replace(dest)


def read_stats(path: Path) -> tuple[dict, np.ndarray]:
    ds = pydicom.dcmread(path)
    arr = ds.pixel_array
    return {
        "patient_id_tag": str(ds.get("PatientID", "")).strip(),
        "rows": int(arr.shape[0]), "cols": int(arr.shape[1]),
        "bits_stored": int(ds.get("BitsStored", 0)),
        "photometric": str(ds.get("PhotometricInterpretation", "")).strip(),
        "n_unique": int(np.unique(arr).size), "pix_min": int(arr.min()), "pix_max": int(arr.max()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }, arr


def fallback(s5cmd: str, key: str, series_urls: list[str], full_shape: tuple[int, int], dest: Path) -> str:
    """Download every file of the lesion's series, keep the one that passes both pixel checks."""
    with tempfile.TemporaryDirectory() as td:
        passing, seen = [], []
        for surl in series_urls:
            for size, url in list_series(s5cmd, surl):
                p = Path(td) / url.rsplit("/", 1)[1]
                fetch(s5cmd, url, p)
                _, arr = read_stats(p)
                is_mask, is_full = pixel_flags(arr, full_shape)
                seen.append(f"{size}B mask={is_mask} full={is_full}")
                if not is_mask and not is_full:
                    passing.append((p, url))
        if len(passing) != 1:
            raise RuntimeError(f"{key}: fallback found {len(passing)} valid crops among [{'; '.join(seen)}]")
        shutil.copyfile(passing[0][0], dest)
        return passing[0][1]


def to_preview(arr: np.ndarray, photometric: str, max_side: int = 512) -> Image.Image:
    a = arr.astype(np.float32)
    if photometric == "MONOCHROME1":
        a = a.max() - a
    lo, hi = np.percentile(a, [0.5, 99.5])
    a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
    im = Image.fromarray(np.rint(a * 255).astype(np.uint8), mode="L")
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return im


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"C:\cbis-ddsm-raw\idc_mass_cc_crops")
    ap.add_argument("--qc", type=int, default=5, help="random crops saved as PNG to outputs/qc/")
    args = ap.parse_args()
    out = Path(args.out)

    from idc_index import index  # imported here so the unit tests do not need idc-index
    client = index.IDCClient()
    s5cmd = str(client.s5cmdPath)
    idc_version = client.get_idc_version()

    keys = load_cc_keys()
    log = pd.read_csv(PREPROCESS_LOG).set_index("image_id")
    missing = set(keys["image_id"]) - set(log.index)
    assert not missing, f"no full-mammogram size in preprocess_log.csv for {sorted(missing)[:5]}"
    full_shape = {k: (int(log.at[i, "rows"]), int(log.at[i, "cols"])) for k, i in zip(keys["key"], keys["image_id"])}

    idx = client.sql_query(
        f"SELECT PatientID, SeriesInstanceUID, SeriesDescription, instanceCount, series_aws_url "
        f"FROM index WHERE collection_id = '{COLLECTION}' "
        f"AND SeriesDescription IN ('{CROP_DESC}', '{MASK_DESC}')")
    idx = idx[idx["PatientID"].isin(set(keys["key"]))]
    no_series = set(keys["key"]) - set(idx["PatientID"])
    assert not no_series, f"lesions without crop/mask series in IDC: {sorted(no_series)[:5]}"

    plan = []
    for key, g in idx.groupby("PatientID", sort=True):
        layout = classify_layout(g)
        use = g if layout != "ayri_seri" else g[g["SeriesDescription"] == CROP_DESC]
        plan.append({"key": key, "layout": layout, "group": g, "use": use})

    # list files of the series the rule needs (metadata only)
    def list_plan(p):
        objs = {r.SeriesInstanceUID: list_series(s5cmd, r.series_aws_url) for r in p["use"].itertuples()}
        desc = dict(zip(p["use"]["SeriesInstanceUID"], p["use"]["SeriesDescription"]))
        uid, size, url = select_object(p["layout"], objs, desc)
        sizes = [s for o in objs.values() for s, _ in o]
        p.update(series_uid=uid, series_description=desc[uid], object_bytes=size, object_url=url,
                 size_ratio=(min(sizes) / max(sizes)) if len(sizes) == 2 else np.nan)
        return p

    with ThreadPoolExecutor(THREADS) as ex:
        plan = list(ex.map(list_plan, plan))
    print(f"IDC {idc_version}: {len(plan)} lesions listed")

    meta = keys.set_index("key")
    for p in plan:
        p["split"] = meta.at[p["key"], "split"]
        p["dest"] = out / SUBDIR[p["split"]] / f"{p['key']}.dcm"
    for d in SUBDIR.values():
        (out / d).mkdir(parents=True, exist_ok=True)

    def download(p):
        if not (p["dest"].exists() and p["dest"].stat().st_size == p["object_bytes"]):
            fetch(s5cmd, p["object_url"], p["dest"])
            return 1
        return 0

    with ThreadPoolExecutor(THREADS) as ex:
        n_new = sum(ex.map(download, plan))
    print(f"downloaded now: {n_new}, already present: {len(plan) - n_new}")

    # pixel verification (+ fallback only for failures)
    rows = []
    for p in plan:
        stats, arr = read_stats(p["dest"])
        is_mask, is_full = pixel_flags(arr, full_shape[p["key"]])
        fb, reason, url = False, "", p["object_url"]
        if is_mask or is_full:
            reason = "mask" if is_mask else "full_size"
            url = fallback(s5cmd, p["key"], list(p["group"]["series_aws_url"]), full_shape[p["key"]], p["dest"])
            fb = True
            stats, arr = read_stats(p["dest"])
            is_mask, is_full = pixel_flags(arr, full_shape[p["key"]])
        m = meta.loc[p["key"]]
        rows.append({
            "key": p["key"], "split": p["split"], "image_id": m["image_id"], "patient_id": m["patient_id"],
            "abnormality_id": m["abnormality_id"], "pathology": m["pathology"], "layout": p["layout"],
            "series_instance_uid": p["series_uid"], "series_description": p["series_description"],
            "object_url": url, "object_bytes": p["dest"].stat().st_size, "size_ratio": p["size_ratio"],
            "local_path": str(p["dest"].relative_to(out)).replace("\\", "/"),
            "full_rows": full_shape[p["key"]][0], "full_cols": full_shape[p["key"]][1], **stats,
            "is_mask": is_mask, "is_full_size": is_full, "patient_id_tag_ok": stats["patient_id_tag"] == p["key"],
            "fallback": fb, "fallback_reason": reason, "idc_version": idc_version,
        })
    man = pd.DataFrame(rows).sort_values(["split", "key"], ascending=[False, True]).reset_index(drop=True)

    # ---------------- checks ----------------
    exp = keys["split"].value_counts().to_dict()
    got = man["split"].value_counts().to_dict()
    assert got == exp, f"lesion counts {got} != CSV {exp}"
    assert set(man["layout"]) <= set(LAYOUTS)
    assert not man["is_mask"].any(), f"mask-like files: {list(man.key[man.is_mask])}"
    assert not man["is_full_size"].any(), f"full-size files: {list(man.key[man.is_full_size])}"
    assert man["patient_id_tag_ok"].all(), f"PatientID tag mismatch: {list(man.key[~man.patient_id_tag_ok])}"
    assert all((out / lp).exists() for lp in man["local_path"])
    n_files = {s: len(list((out / d).glob("*.dcm"))) for s, d in SUBDIR.items()}
    assert n_files == exp, f"files on disk {n_files} != {exp}"
    print("ALL CHECKS PASSED")

    man.to_csv(out / "manifest.csv", index=False)
    man.to_csv(OUT_DIR / "crops_manifest.csv", index=False)

    # ---------------- QC previews ----------------
    if args.qc:
        QC_DIR.mkdir(parents=True, exist_ok=True)
        pick = man.sample(n=args.qc, random_state=SEED)
        for r in pick.itertuples():
            ds = pydicom.dcmread(out / r.local_path)
            to_preview(ds.pixel_array, r.photometric).save(QC_DIR / f"crop_{r.key}.png")
        pick[["key", "split", "layout", "pathology", "rows", "cols", "n_unique", "pix_min", "pix_max"]].to_csv(
            QC_DIR / "qc_sample.csv", index=False)

    # ---------------- summary ----------------
    tab = man.pivot_table(index="layout", columns="split", values="key", aggfunc="size", fill_value=0)
    tab = tab.reindex(index=list(LAYOUTS), columns=["train", "test"], fill_value=0)
    ts = man[man.layout != "ayri_seri"]
    nfb = int(man["fallback"].sum())
    body = "\n".join([
        f"- Source: NCI IDC {idc_version} via idc-index, collection `{COLLECTION}`; "
        f"lesions = CC rows of the Mass CSVs (train {exp['train']}, test {exp['test']}); all matched in IDC.",
        "- Layout counts (train / test): " + "; ".join(
            f"{l} {tab.at[l, 'train']} / {tab.at[l, 'test']}" for l in LAYOUTS) + ".",
        f"- Size rule on the {len(ts)} two-file series: crop/mask byte ratio max {ts.size_ratio.max():.3f} "
        f"(median {ts.size_ratio.median():.3f}).",
        f"- Downloaded crops: {len(man)} files, {man.object_bytes.sum() / 1e6:.1f} MB; "
        f"rows {man.rows.min()}-{man.rows.max()}, cols {man.cols.min()}-{man.cols.max()}; "
        f"distinct pixel values min {man.n_unique.min()}; BitsStored "
        + ", ".join(f"{k}={v}" for k, v in man.bits_stored.value_counts().items())
        + "; Photometric " + ", ".join(f"{k}={v}" for k, v in man.photometric.value_counts().items()) + ".",
        f"- Pixel check: mask-like 0, full-mammogram size 0, PatientID tag mismatch 0 (after fallback). "
        f"Fallback cases: {nfb}" + (f" ({', '.join(man.key[man.fallback])})." if nfb else "."),
        f"- QC previews: {args.qc} random crops (seed {SEED}) in `outputs/qc/` (git-ignored).",
    ])
    update_notes_section(ROOT / "docs" / "notes.md", "download_crops", body)

    pd.set_option("display.width", 200)
    print("\n=== LAYOUTS ===")
    print(tab.to_string())
    print(f"\nfallback cases: {nfb}")
    print(man.groupby("split")[["object_bytes", "rows", "cols", "n_unique"]].describe().T.round(0).to_string())


if __name__ == "__main__":
    main()
