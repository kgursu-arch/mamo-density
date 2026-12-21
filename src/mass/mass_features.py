r"""Stage A3: cache frozen ResNet-18 features (512 values) once per condition (LOCKED_RULES section 3).

No labels are used here. Existing caches are never overwritten.
Run: venv\Scripts\python src\mass\mass_features.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from mass_common import CONDITIONS, FEAT_DIR, FLIP_NAME, OUT_DIR, SPLIT_CSV, sha256
from mass_images import degrade, load_png

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def backbone(device: str) -> nn.Module:
    torch.backends.cudnn.allow_tf32 = False  # TF32 changes features by ~4e-3 and makes them batch-dependent
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Identity()
    return m.requires_grad_(False).eval().to(device)


@torch.no_grad()
def extract(model: nn.Module, imgs: np.ndarray, device: str, batch: int = 64) -> np.ndarray:
    """imgs: (n, 224, 224) float32 in [0, 1] -> (n, 512)."""
    out = []
    for i in range(0, len(imgs), batch):
        x = torch.from_numpy(imgs[i:i + batch])[:, None].repeat(1, 3, 1, 1)
        out.append(model(((x - MEAN) / STD).to(device)).cpu().numpy())
    return np.concatenate(out)


def images(keys, condition: str, hflip: bool = False) -> np.ndarray:
    x = np.stack([degrade(load_png(k), condition) for k in keys])
    return x[:, :, ::-1].copy() if hflip else x


def main() -> None:
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(SPLIT_CSV)
    jobs = {c: (df.key.tolist(), c, False) for c in CONDITIONS}
    jobs[FLIP_NAME] = (df[df.split == "train"].key.tolist(), "clean", True)
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    model, rows = backbone(device), []
    for name, (keys, cond, flip) in jobs.items():
        path = FEAT_DIR / f"{name}.npz"
        if path.exists():
            print(f"{name}: already cached, kept")
        else:
            np.savez(path, keys=np.array(keys), x=extract(model, images(keys, cond, flip), device))
        with np.load(path) as z:
            x, k = z["x"], z["keys"]
        if k.tolist() != keys or x.shape != (len(keys), 512) or not np.isfinite(x).all():
            raise SystemExit(f"{name}: cache is inconsistent with split.csv")
        rows.append({"name": name, "n": len(x), "dim": x.shape[1], "sha256": sha256(path)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT_DIR / "features_manifest.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
