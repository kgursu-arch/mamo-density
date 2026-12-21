"""Shared paths and constants for the mass-classification project (values: LOCKED_RULES.md)."""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSV_DIR = ROOT / "data" / "csv"
CROPS_MANIFEST = ROOT / "outputs" / "crops_manifest.csv"
SPLIT_CSV = ROOT / "splits" / "mass" / "split.csv"
OUT_DIR = ROOT / "outputs" / "mass"
CACHE = ROOT / "data" / "mass"  # git-ignored
PNG_DIR = CACHE / "cache_224"
FEAT_DIR = CACHE / "features"
CROPS_DIR = Path(r"C:\cbis-ddsm-raw\idc_mass_cc_crops")

SEED = 42
SIZE = 224
CONDITIONS = ("clean", "blur1", "blur2", "res112", "res56")
FLIP_NAME = "clean_hflip_train"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
