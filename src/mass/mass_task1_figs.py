r"""Report figures, drawn from the committed tables in outputs/mass/task1 (nothing there is written).

review_curve.png: same data as outputs/mass/task1/review_curve.png, in two rows at the printed size.
examples.png: three high-confidence errors picked by rule: the highest-ranked false positive in clean,
false negative in clean, and false negative in blur sigma 2.
Run: venv\Scripts\python src\mass\mass_task1_figs.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from mass_common import OUT_DIR, ROOT
from mass_images import degrade, load_png

PICKS = (("clean", "FP", "Temiz, yanlış pozitif"), ("clean", "FN", "Temiz, yanlış negatif"),
         ("blur2", "FN", "Blur sigma 2, yanlış negatif"))
FIGS = ROOT / "report" / "mass" / "task1" / "figs"
TITLES = {"clean": "Temiz", "blur1": "Sigma 1", "blur2": "Sigma 2", "res112": "112", "res56": "56"}


def review_curve() -> None:
    curve = pd.read_csv(OUT_DIR / "task1" / "review_curve.csv")
    # 6.7 in = text width of the A4 page, so the font sizes below are the printed sizes
    fig = plt.figure(figsize=(6.7, 3.9), layout="constrained")
    grid = fig.add_gridspec(2, 4, height_ratios=(1.15, 1))
    top = fig.add_subplot(grid[0, :2])
    axes = [top] + [fig.add_subplot(grid[1, i], sharex=top, sharey=top) for i in range(4)]
    for i, (ax, (cond, title)) in enumerate(zip(axes, TITLES.items())):
        q = curve[curve.condition == cond]
        x = q.fraction * 100
        ax.fill_between(x, q.random_error_lo, q.random_error_hi, color="#d9d9d9", lw=0,
                        label="Rastgele ayırma, %2.5–97.5 aralığı")
        ax.plot(x, q.random_error_mean, color="#666666", lw=1.5, ls="--", label="Rastgele ayırma, ortalama")
        ax.plot(x, q.kept_error_rate, color="#257de0", lw=2, marker="o", ms=4, label="Belirsizliğe göre ayırma")
        ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold")
        ax.tick_params(labelsize=9, labelleft=i < 2)
        ax.grid(alpha=0.25, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    top.set(xticks=(0, 10, 20, 30, 40, 50), yticks=(0.2, 0.3, 0.4), ylim=(0.18, 0.45))
    for ax in axes[1:]:
        ax.tick_params(axis="x", labelsize=8.5)
    side = fig.add_subplot(grid[0, 2:])
    side.axis("off")
    side.legend(*top.get_legend_handles_labels(), fontsize=9.5, frameon=False, loc="center left")
    fig.supxlabel("İncelemeye bırakılan (%)", fontsize=10)
    fig.supylabel("Kalan vakalarda hata oranı", fontsize=10)
    fig.savefig(FIGS / "review_curve.png", dpi=250, facecolor="white")
    plt.close(fig)


def examples() -> None:
    h = pd.read_csv(OUT_DIR / "task1" / "high_confidence_errors.csv").sort_values("rank")
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.55), layout="constrained")
    for letter, ax, (cond, kind, title) in zip("ABC", axes, PICKS):
        r = h[(h.condition == cond) & (h.error_type == kind)].iloc[0]
        ax.imshow(degrade(load_png(r.key), cond), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{letter}. {title}\n{r.key.replace('Mass-Test_', '')}, p = {r.p_calibrated:.2f}", fontsize=10)
        ax.axis("off")
        print(letter, r.key, cond, kind, round(r.p_calibrated, 3))
    fig.savefig(FIGS / "examples.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    FIGS.mkdir(parents=True, exist_ok=True)
    review_curve()
    examples()
