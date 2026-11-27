"""Grid of 10 processed images (5 lower, 5 higher density) for visual inspection.

Outputs: outputs/inspect_10.png (224 cache), outputs/inspect_10_512.png (512 cache)
Run    : venv\\Scripts\\python src\\inspect_samples.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

SEED = 42
N_PER_CLASS = 5
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"


def main() -> None:
    log = pd.read_csv(OUT_DIR / "preprocess_log.csv")
    picks = []
    for lab in (0, 1):
        pool = log[log.label == lab]
        n = min(N_PER_CLASS, len(pool))
        if n < N_PER_CLASS:
            print(f"WARNING: only {n} processed images with label {lab}")
        picks.append(pool.sample(n=n, random_state=SEED))
    picks = pd.concat(picks, ignore_index=True)
    picks[["image_id", "split", "density", "label", "photometric"]].to_csv(OUT_DIR / "inspect_10.csv", index=False)

    for size, name in ((224, "inspect_10.png"), (512, "inspect_10_512.png")):
        fig, axes = plt.subplots(2, N_PER_CLASS, figsize=(3.2 * N_PER_CLASS, 7.4))
        for ax in axes.ravel():
            ax.axis("off")
        for row, lab in enumerate((0, 1)):
            sub = picks[picks.label == lab].reset_index(drop=True)
            for col, r in sub.iterrows():
                im = Image.open(ROOT / "data" / f"cache_{size}" / f"{r.image_id}.png")
                ax = axes[row, col]
                ax.imshow(im, cmap="gray", vmin=0, vmax=255)
                short = r.image_id.replace("Mass-Training_", "TR_").replace("Mass-Test_", "TE_")
                ax.set_title(f"{short}\nd={r.density} {r.split} {r.photometric}", fontsize=8)
        fig.suptitle(f"Top: lower density (1-2)   Bottom: higher density (3-4)   [{size}x{size}]", fontsize=10)
        fig.tight_layout()
        fig.savefig(OUT_DIR / name, dpi=110)
        plt.close(fig)
        print(f"saved outputs/{name}")


if __name__ == "__main__":
    main()
