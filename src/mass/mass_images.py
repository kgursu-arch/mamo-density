r"""Stage A2: crop DICOM -> 224x224 PNG, plus the image degradations (LOCKED_RULES section 3).

Run: venv\Scripts\python src\mass\mass_images.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import torch
from PIL import Image
from torchvision.transforms.functional import gaussian_blur

from mass_common import CROPS_DIR, OUT_DIR, PNG_DIR, SIZE, SPLIT_CSV

SATURATED = 65535
P_LO, P_HI = 0.5, 99.5
BOX, BICUBIC = Image.Resampling.BOX, Image.Resampling.BICUBIC


def normalize(raw: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Percentiles over non-saturated pixels; saturated pixels clip to 1."""
    a = raw.astype(np.float32)
    lo, hi = np.percentile(a[raw != SATURATED], [P_LO, P_HI])
    if hi <= lo:
        raise ValueError(f"degenerate range {lo}..{hi}")
    return np.clip((a - lo) / (hi - lo), 0, 1).astype(np.float32), float(lo), float(hi)


def pad_square(img: np.ndarray) -> np.ndarray:
    h, w = img.shape
    s = max(h, w)
    out = np.zeros((s, s), np.float32)
    top, left = (s - h) // 2, (s - w) // 2
    out[top:top + h, left:left + w] = img
    return out


def resize(img: np.ndarray, size: int) -> np.ndarray:
    """BOX when shrinking, BICUBIC when enlarging; clipped to [0, 1]."""
    if img.shape[0] == size:
        return img
    method = BOX if img.shape[0] > size else BICUBIC
    return np.clip(np.asarray(Image.fromarray(img).resize((size, size), method)), 0, 1).astype(np.float32)


def to_input(raw: np.ndarray) -> tuple[np.ndarray, dict]:
    img, lo, hi = normalize(raw)
    small = resize(pad_square(img), SIZE)
    s = max(raw.shape)
    info = {"rows": raw.shape[0], "cols": raw.shape[1], "p_lo": lo, "p_hi": hi,
            "frac_saturated": float((raw == SATURATED).mean()),
            "resize": "BOX" if s > SIZE else "BICUBIC" if s < SIZE else "none"}
    return np.rint(small * 255).astype(np.uint8), info


def degrade(img: np.ndarray, condition: str) -> np.ndarray:
    """img: float32 224x224 in [0, 1]. Applied before ImageNet normalization."""
    if condition == "clean":
        return img
    if condition in ("blur1", "blur2"):
        sigma = int(condition[-1])
        k = 2 * 3 * sigma + 1  # radius 3 sigma -> 7 / 13; torchvision pads with reflection
        return gaussian_blur(torch.from_numpy(img.copy())[None, None], [k, k], [float(sigma)] * 2)[0, 0].numpy()
    if condition in ("res112", "res56"):
        return resize(resize(img, int(condition[3:])), SIZE)
    raise ValueError(condition)


def load_png(key: str) -> np.ndarray:
    return np.asarray(Image.open(PNG_DIR / f"{key}.png"), dtype=np.float32) / 255.0


def main() -> None:
    df = pd.read_csv(SPLIT_CSV)
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in df.itertuples():
        ds = pydicom.dcmread(CROPS_DIR / Path(r.crop_path))
        if ds.PhotometricInterpretation != "MONOCHROME2" or ds.BitsStored != 16:
            raise ValueError(f"{r.key}: unexpected DICOM format")
        png, info = to_input(ds.pixel_array)
        Image.fromarray(png).save(PNG_DIR / f"{r.key}.png")
        rows.append({"key": r.key, "split": r.split, **info})
    log = pd.DataFrame(rows)
    log.to_csv(OUT_DIR / "preprocess_log.csv", index=False)
    print(f"PNGs: {len(log)}")
    print(log.groupby(["split", "resize"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
