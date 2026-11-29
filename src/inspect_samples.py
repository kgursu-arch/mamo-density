"""Grid of 10 processed images (5 lower, 5 higher density) for visual inspection.

Outputs: outputs/inspect/inspect_10.png (224 cache), outputs/inspect/inspect_10_512.png (512 cache)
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
INSPECT_DIR = OUT_DIR / "inspect"


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-class", type=int, default=N_PER_CLASS)
    ap.add_argument("--name", default="inspect_10", help="output basename in outputs/inspect/")
    ap.add_argument("--sizes", default="224,512")
    ap.add_argument("--splits", default="train,val,test",
                    help="which splits to sample from (text check uses train,val to keep test unseen)")
    args = ap.parse_args()
    n_pc, cols = args.n_per_class, min(args.n_per_class, 5)
    rows_per_class = -(-n_pc // cols)

    INSPECT_DIR.mkdir(exist_ok=True)
    log = pd.read_csv(OUT_DIR / "preprocess_log.csv")
    log = log[log.split.isin(args.splits.split(","))]
    picks = []
    for lab in (0, 1):
        pool = log[log.label == lab]
        n = min(n_pc, len(pool))
        if n < n_pc:
            print(f"WARNING: only {n} processed images with label {lab}")
        picks.append(pool.sample(n=n, random_state=SEED))
    picks = pd.concat(picks, ignore_index=True)
    picks[["image_id", "split", "density", "label", "photometric"]].to_csv(INSPECT_DIR / f"{args.name}.csv", index=False)

    for size in (int(s) for s in args.sizes.split(",")):
        name = f"{args.name}.png" if size == 224 else f"{args.name}_{size}.png"
        fig, axes = plt.subplots(2 * rows_per_class, cols, figsize=(3.2 * cols, 3.7 * 2 * rows_per_class),
                                 squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for c_idx, lab in enumerate((0, 1)):
            sub = picks[picks.label == lab].reset_index(drop=True)
            for k, r in sub.iterrows():
                im = Image.open(ROOT / "data" / f"cache_{size}" / f"{r.image_id}.png")
                ax = axes[c_idx * rows_per_class + k // cols, k % cols]
                ax.imshow(im, cmap="gray", vmin=0, vmax=255)
                short = r.image_id.replace("Mass-Training_", "TR_").replace("Mass-Test_", "TE_")
                ax.set_title(f"#{c_idx * n_pc + k + 1} {short}\nd={r.density} {r.split}", fontsize=8)
        fig.suptitle(f"Top half: lower density (1-2)   Bottom half: higher density (3-4)   [{size}x{size}]",
                     fontsize=10)
        fig.tight_layout()
        fig.savefig(INSPECT_DIR / name, dpi=110)
        plt.close(fig)
        print(f"saved outputs/inspect/{name}")


if __name__ == "__main__":
    main()
