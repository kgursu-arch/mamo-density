"""Report figures with large, legible titles, built only from saved outputs (no model is run).

Inputs : outputs/errors/errors.csv, outputs/vlm_test/task2_per_image.csv, data/cache_512/*.png
Outputs: report/figs/fig1_cnn_errors.png, report/figs/fig2_task2_failures.png
Run    : venv\\Scripts\\python src\\make_report_figs.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figs"
FONT = 22
TASK2_IDS = ["Mass-Test_P_00951_LEFT_CC", "Mass-Test_P_01787_LEFT_CC", "Mass-Test_P_01716_RIGHT_CC",
             "Mass-Test_P_01322_RIGHT_CC", "Mass-Test_P_00837_RIGHT_CC", "Mass-Test_P_00544_LEFT_CC",
             "Mass-Test_P_00636_RIGHT_CC", "Mass-Test_P_01257_RIGHT_CC"]


def short(iid: str) -> str:
    return iid.replace("Mass-Test_", "").rsplit("_", 2)[0]


def panel(rows, titles, ncols, path):
    nrows = -(-len(rows) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4.9 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, iid, t in zip(axes.ravel(), rows, titles):
        ax.imshow(Image.open(ROOT / "data" / "cache_512" / f"{iid}.png"), cmap="gray", vmin=0, vmax=255)
        ax.set_title(t, fontsize=FONT)
    fig.tight_layout()
    fig.savefig(path, dpi=80, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    e = pd.read_csv(ROOT / "outputs" / "errors" / "errors.csv")
    panel(e.image_id.tolist(),
          [f"{short(r.image_id)} · d={r.density}\n{'FP' if r.label == 0 else 'FN'} · p(high)={r.prob_high:.2f}"
           for r in e.itertuples()], 4, OUT / "fig1_cnn_errors.png")

    d = pd.read_csv(ROOT / "outputs" / "vlm_test" / "task2_per_image.csv").set_index("image_id").loc[TASK2_IDS]
    vlm = {"HIGHER_DENSITY": "HIGHER", "LOWER_DENSITY": "LOWER"}
    panel(TASK2_IDS,
          [f"{short(i)} · d={r.density}\nCNN {r.cnn_prob_high:.2f} · VLM {vlm.get(r.parsed_strict, r.parsed_strict)}"
           for i, r in d.iterrows()], 4, OUT / "fig2_task2_failures.png")
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()
