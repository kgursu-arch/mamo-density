"""Task 1 / Steps B+C: map split.csv image_ids to DICOMs, preprocess, cache PNGs.

- B: for every image_id in splits/split.csv find <raw>/manifest-*/CBIS-DDSM/<image_id>/**/*.dcm
     -> outputs/dicom_map.csv (status: matched / missing / multiple / too_new)
- C: read DICOM (pydicom), invert if MONOCHROME1, percentile-normalize (0.5-99.5),
     pad to square with black (aspect kept), resize (area/BOX), save 8-bit PNG at
     224 (CNN) and 512 (VLM) -> data/cache_224, data/cache_512
     per-image stats -> outputs/preprocess_log.csv (upserted)
Re-runnable: images whose PNGs exist are skipped unless --force.
Run: venv\\Scripts\\python src\\preprocess.py --raw C:\\cbis-ddsm-raw
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_labels import update_notes_section  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SPLIT_CSV = ROOT / "splits" / "split.csv"
OUT_DIR = ROOT / "outputs"
SIZES = (224, 512)
CACHE = {s: ROOT / "data" / f"cache_{s}" for s in SIZES}
P_LO, P_HI = 0.5, 99.5
MIN_AGE_S = 60  # skip DICOMs modified in the last minute (may still be downloading)
DEVICE_TAGS = ["Manufacturer", "ManufacturerModelName", "SecondaryCaptureDeviceManufacturer",
               "SecondaryCaptureDeviceManufacturerModelName", "ConversionType", "Modality"]


def build_map(raw: Path, image_ids: list[str]) -> pd.DataFrame:
    dirs: dict[str, list[Path]] = {}
    for d in raw.glob("manifest-*/CBIS-DDSM/*"):
        if d.is_dir():
            dirs.setdefault(d.name, []).append(d)
    now = time.time()
    rows = []
    for iid in image_ids:
        found = dirs.get(iid, [])
        dcms = [p for d in found for p in d.rglob("*.dcm")]
        if not dcms:
            status, rel = "missing", ""
        elif len(dcms) > 1:
            status, rel = "multiple", ";".join(str(p.relative_to(raw)) for p in dcms)
        else:
            rel = str(dcms[0].relative_to(raw))
            status = "too_new" if now - dcms[0].stat().st_mtime < MIN_AGE_S else "matched"
        rows.append({"image_id": iid, "status": status, "rel_path": rel})
    return pd.DataFrame(rows)


def to_square_resized(img01: np.ndarray, size: int) -> np.ndarray:
    h, w = img01.shape
    s = max(h, w)
    canvas = np.zeros((s, s), dtype=np.float32)
    top, left = (s - h) // 2, (s - w) // 2
    canvas[top:top + h, left:left + w] = img01
    small = Image.fromarray(canvas, mode="F").resize((size, size), Image.Resampling.BOX)
    return np.clip(np.rint(np.asarray(small) * 255.0), 0, 255).astype(np.uint8)


def process_one(path: Path) -> tuple[dict, dict[int, np.ndarray]]:
    ds = pydicom.dcmread(path)
    arr = ds.pixel_array.astype(np.float32)
    pi = str(ds.get("PhotometricInterpretation", "")).strip()
    bits = int(ds.get("BitsStored", 16))
    raw_min, raw_max = float(arr.min()), float(arr.max())
    inverted = pi == "MONOCHROME1"
    if inverted:
        arr = float(2 ** bits - 1) - arr
    # Percentiles ignore saturated pixels (raw == 2^bits-1: film edges/labels); those still clip to 1.0.
    sat = ds.pixel_array == 2 ** bits - 1
    lo, hi = np.percentile(arr[~sat] if (~sat).any() else arr, [P_LO, P_HI])
    if hi <= lo:
        raise ValueError(f"degenerate intensity range lo={lo} hi={hi}")
    img01 = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    stats = {
        "photometric": pi, "inverted": inverted, "rows": arr.shape[0], "cols": arr.shape[1],
        "bits_stored": bits, "bits_allocated": int(ds.get("BitsAllocated", 0)),
        "raw_min": raw_min, "raw_max": raw_max, "p_lo": float(lo), "p_hi": float(hi),
        "frac_at_bitmax": float((ds.pixel_array == 2 ** bits - 1).mean()),
    }
    for t in DEVICE_TAGS:
        stats[t] = str(ds.get(t, "")).strip()
    return stats, {s: to_square_resized(img01, s) for s in SIZES}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=r"C:\cbis-ddsm-raw")
    ap.add_argument("--force", action="store_true", help="re-process everything")
    ap.add_argument("--limit", type=int, default=0, help="process at most N new images (testing)")
    args = ap.parse_args()
    raw = Path(args.raw)

    split = pd.read_csv(SPLIT_CSV)
    for d in CACHE.values():
        d.mkdir(parents=True, exist_ok=True)

    # ---- B: mapping ----
    dmap = build_map(raw, split["image_id"].tolist())
    dmap.to_csv(OUT_DIR / "dicom_map.csv", index=False)
    print("=== DICOM MAP ===")
    print(dmap.merge(split[["image_id", "split"]]).groupby(["split", "status"]).size().unstack(fill_value=0).to_string())

    # ---- C: preprocessing ----
    log_path = OUT_DIR / "preprocess_log.csv"
    log = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame(columns=["image_id"])
    done_ids = set(log["image_id"])

    todo = []
    for r in dmap[dmap.status == "matched"].itertuples():
        have_png = all((CACHE[s] / f"{r.image_id}.png").exists() for s in SIZES)
        if args.force or not (have_png and r.image_id in done_ids):
            todo.append(r)
    if args.limit:
        todo = todo[: args.limit]
    print(f"\nmatched={int((dmap.status == 'matched').sum())}  to_process={len(todo)}  "
          f"already_done={int((dmap.status == 'matched').sum()) - len(todo) if not args.limit else 'n/a'}")

    meta = split.set_index("image_id")[["split", "label", "density"]]
    new_rows, errors = [], []
    t0 = time.time()
    for i, r in enumerate(todo, 1):
        try:
            stats, imgs = process_one(raw / r.rel_path)
        except Exception as e:  # noqa: BLE001  (log and retry next run)
            errors.append((r.image_id, repr(e)))
            continue
        for s, im in imgs.items():
            Image.fromarray(im, mode="L").save(CACHE[s] / f"{r.image_id}.png")
        new_rows.append({"image_id": r.image_id, **meta.loc[r.image_id].to_dict(), "rel_path": r.rel_path, **stats})
        if i % 25 == 0:
            print(f"  {i}/{len(todo)}  {time.time() - t0:.0f}s")

    if new_rows:
        new = pd.DataFrame(new_rows)
        keep = log[~log["image_id"].isin(new["image_id"])]
        log = new if keep.empty else pd.concat([keep, new], ignore_index=True)
        log = log.sort_values("image_id").reset_index(drop=True)
        log.to_csv(log_path, index=False)

    print(f"\nprocessed now={len(new_rows)}  errors={len(errors)}  total in log={len(log)}")
    for iid, e in errors:
        print(f"  ERROR {iid}: {e}")

    if len(log):
        print("\n=== PhotometricInterpretation ===")
        print(log.groupby(["photometric", "inverted"]).size().to_string())
        print("\n=== BitsStored ===")
        print(log["bits_stored"].value_counts().to_string())
        dev_cols = [c for c in DEVICE_TAGS if c in log and log[c].fillna("").astype(str).str.len().gt(0).any()]
        print("\n=== Device tags present ===", dev_cols or "none")
        for c in dev_cols:
            print(f"-- {c}"); print(log[c].fillna("").value_counts().to_string())

        pi_txt = ", ".join(f"{k}={v}" for k, v in log["photometric"].value_counts().items())
        bits_txt = ", ".join(f"{k}={v}" for k, v in log["bits_stored"].value_counts().items())
        dev_txt = "; ".join(
            f"{c}: " + ", ".join(f"{k or '(empty)'}={v}" for k, v in log[c].fillna("").value_counts().items())
            for c in dev_cols) or "no manufacturer/device tags present in the DICOM headers"
        body = "\n".join([
            f"- Processed images: {len(log)} / {len(split)} (re-run as download completes).",
            f"- PhotometricInterpretation: {pi_txt}. MONOCHROME1 images are inverted (2^BitsStored-1 - x).",
            f"- BitsStored: {bits_txt}.",
            f"- Device tags: {dev_txt}.",
            f"- Normalization: per-image percentile clip [{P_LO}, {P_HI}] -> [0,1], percentiles computed on "
            "non-saturated pixels only (raw != 2^bits-1); saturated pixels still clip to white. Min-max was rejected "
            "because digitized films contain saturated labels/markers/film edges that would compress breast contrast. "
            "Trade-off: per-image stretching weakens absolute brightness differences between images.",
            "- Geometry: pad shorter side with black to a centered square (aspect ratio kept, no stretching), "
            "then area (BOX) downsampling. No cropping; film labels/markers are kept.",
            "- Cache sizes: 224x224 for the CNN (ResNet-18 input). 512x512 for the VLM: Qwen3-VL encodes "
            "32x32-pixel patches as one visual token, so 224 gives only 7x7=49 tokens (too coarse for tissue "
            "texture) while 512 gives 16x16=256 tokens, still cheap for a 2B model on 12 GB (512 tokens for a pair). "
            "The uniform-gray control image uses the same 512x512 size.",
        ])
        update_notes_section(ROOT / "docs" / "notes.md", "preprocess", body)


if __name__ == "__main__":
    main()
