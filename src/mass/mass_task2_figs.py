r"""Task 2 report figure: the three examples picked by rule in outputs/mass/task2/test/examples.csv (nothing there is written).

Run: venv\Scripts\python src\mass\mass_task2_figs.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from mass_common import OUT_DIR, ROOT
from mass_images import degrade, load_png

OUT = ROOT / "report" / "mass" / "task2" / "figs" / "examples.png"


def main() -> None:
    a, b, c = pd.read_csv(OUT_DIR / "task2" / "test" / "examples.csv").itertuples()
    panels = ((a, "clean", "A. Yakalanan hata, temiz", a.p_clean), (b, "clean", "B. Yüksek güvenli hata, temiz", b.p_clean),
              (c, "clean", "C. Küme değişimi, temiz", c.p_clean), (c, "blur2", "C. Küme değişimi, sigma 2", c.p_blur2))
    fig, axes = plt.subplots(1, 4, figsize=(9, 2.25), layout="constrained")
    for ax, (r, cond, title, p) in zip(axes, panels):
        ax.imshow(degrade(load_png(r.key), cond), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{title}\n{r.key.replace('Mass-Test_', '')}, p = {p:.2f}", fontsize=8.5)
        ax.axis("off")
        print(r.key, cond, round(p, 3))
    fig.savefig(OUT, dpi=170, facecolor="white")


if __name__ == "__main__":
    main()
