"""Every number in the Task 1 report must match the committed result files.

1. Each statement below is rebuilt from the CSVs and must appear in report.md word for word.
2. After removing those statements, any number left in the report must be on the short list of fixed settings.
Run: venv\\Scripts\\python -m unittest tests.mass.test_report_task1
"""
import json
import re
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "outputs" / "mass" / "task1"
REPORT = ROOT / "report" / "mass" / "task1" / "report.md"
NAMES = {"clean": "Temiz", "blur1": "Sigma 1", "blur2": "Sigma 2", "res112": "112", "res56": "56"}
BAD = list(NAMES)[1:]

# Settings and names from LOCKED_RULES.md, not results. Removed once each, exactly as written.
# "¤" marks a statement that was already checked.
FIXED = [
    "# Görev 1:", "En belirsiz %20 ¤", "%95 güven aralığı", "Blur sigma 2'de", "## 1.", "Görev 2'ye", "ResNet-18",
    "dropout 0.3", "224×224 girişte", "sigma 1 ve 2 piksel", "112 veya 56 piksele indirip 224'e",
    "En belirsiz %10 ¤ ve %20 ¤", "1000 rastgele ayırma, %2.5–97.5 aralığı", "temiz + %20", "2000 tekrarlı",
    "## 2.", "| Koşul | AUROC (%95 GA) | Dengeli doğruluk (%95 GA) | Duyarlılık (%95 GA) |", "Hata, %10 | Hata, %20 |",
    "Rastgele %20 | Kaçan, %20 |", '"Hata, %10 / %20" ve "Kaçan, %20"', "GA'ların hiçbiri 0'ı içermiyor",
    "## 3.", "**Şekil 1.**", "Dikey eksen 0'dan başlamıyor", "aralık 0.5'i", "bu üç GA 0.5'in üstünde",
    "(1 = zor görünür, 5 = belirgin)", "## 4.", "Düşük (1–2)", "Yüksek (3–4)",
    "Hata / %20 sonrası | Yüksek", "Hata / %20 sonrası |", "## 5.", "**Şekil 2.**", "**C. Blur sigma 2,",
    "Üçü de %20 incelemeye girmedi. Sigma 2 ve 56'da", "## 6.", "224×224'e getirildi",
]


def table(name: str) -> pd.DataFrame:
    return pd.read_csv(RES / f"{name}.csv")


def n3(v) -> str:
    return f"{v:.3f}".replace("-", "−")


def expected() -> list:
    perf = table("performance").set_index(["condition", "density_group"])
    rev = table("review").set_index(["condition", "density_group", "fraction"])
    flips = table("flips").set_index(["condition", "density_group"])
    diff = table("paired_differences").set_index(["condition", "density_group", "measure"])
    hard = table("hard_cases").set_index("condition")
    high = table("high_confidence_errors").sort_values("rank")
    pred = table("predictions").set_index(["key", "condition"])
    split = pd.read_csv(ROOT / "splits" / "mass" / "split.csv")
    lock = json.loads((ROOT / "outputs" / "mass" / "training" / "locked_values.json").read_text(encoding="utf-8"))

    a = {c: perf.loc[(c, "all")] for c in NAMES}
    r10 = {c: rev.loc[(c, "all", 0.1)] for c in NAMES}
    r20 = {c: rev.loc[(c, "all", 0.2)] for c in NAMES}
    f = {c: flips.loc[(c, "all")] for c in BAD}
    m, b2, d = r20["clean"], a["blur2"], diff.loc[("blur2", "all", "auroc")]
    low, dense = perf.loc[("clean", "low")], perf.loc[("clean", "high")]
    n, mal = int(a["clean"].n), int(a["clean"].malignant)
    size = split["split"].value_counts()
    fps = [int(a[c].fp) for c in BAD]

    def ci(x, k):
        return f"{x[k]:.3f} ({x[k + '_lo']:.3f}–{x[k + '_hi']:.3f})"

    def rnd(x):
        return f"{n3(x.random_error_lo)}–{n3(x.random_error_hi)}"

    out = [
        # opening
        f"({m.reviewed} vaka) incelemeye bırakıldığında kalan vakalardaki hata oranı {n3(m.error_rate_without_review)}'den "
        f"{n3(m.kept_error_rate)}'a indi. Aynı sayıda vakayı rastgele ayırınca aralık {rnd(m)} oldu.",
        f"azalma {n3(m.error_reduction)}, ", f"{n3(m.error_reduction_lo)} ile {n3(m.error_reduction_hi)}.",
        f"kaçan malign {a['clean'].fn:.0f}'den {b2.fn:.0f}'e çıkarken toplam hata yalnızca {n3(a['clean'].error_rate)}'den "
        f"{n3(b2.error_rate)}'e değişiyor",
        # methods
        f"train {size['train']}, val (doğrulama) {size['val']}, ", f"kalibrasyon {size['cal']} kitle",
        f"Resmi test: {n} kitle, {mal} malign, {split[split["split"] == 'test'].patient_id.nunique()} hasta",
        f"karar eşiği ({lock['models']['deterministic']['threshold']:.3f})", f"T = {lock['temperature']:.3f}",
        f"({r10['clean'].reviewed})", f"({m.reviewed}) ayrıldı", f"Aynı {size['val']} val kitlesi",
        f"kalibre eşik {lock['calibrated_threshold']:.3f}",
        # results text
        f"Kaçan malign /{mal} | Yanlış alarm /{n - mal} |",
        f"%10'da {n3(r10['clean'].decided_rate)}, %20'de {n3(m.decided_rate)}",
        f"doğru bulunan {f['blur1'].clean_tp} malign kitleden sigma 1'de {f['blur1'].tp_to_fn}'si, sigma 2'de "
        f"{f['blur2'].tp_to_fn}'ü, 112'de {f['res112'].tp_to_fn}'ü, 56'da {f['res56'].tp_to_fn}'u kaçtı",
        "sırasıyla {}, {}, {} ve {}.".format(*(f[c].fn_to_tp for c in BAD)),
        f"{a['clean'].fp:.0f}'dan {min(fps)}–{max(fps)}'e indi", f"{mal}/{n} = {mal / n:.3f} hata",
        f"yalnızca sigma 2'de gösterildi: {n3(d.difference)} ({n3(d.lo)} ile {n3(d.hi)})",
        # review text
        f"AUROC'u {n3(hard.uncertainty_error_auroc['clean'])} ({n3(hard.auroc_lo['clean'])}–{n3(hard.auroc_hi['clean'])})",
        f"Ayrılan {m.reviewed} vakanın {m.reviewed_that_are_errors}'sı gerçekten hataydı, "
        f"{m.reviewed - m.reviewed_that_are_errors}'u zaten doğruydu",
        f"%10'da kalan hata azalmadı ({n3(r10['clean'].kept_error_rate)})",
        f"kaçan malign {m.missed_without_review}'den {m.missed_malignant}'ye indi; rastgele ayırmada ortalama "
        f"{m.random_missed_mean:.1f}",
        f"sigma 2 + %20'de ({n3(r20['blur2'].kept_error_rate)}; rastgele {rnd(r20['blur2'])})",
        f"112 + %10'da ({n3(r10['res112'].kept_error_rate)}; rastgele {rnd(r10['res112'])})",
        "sigma 2'de {}, 112'de {}, 56'da {};".format(
            *(n3(hard.uncertainty_error_auroc[c]) for c in ("blur2", "res112", "res56"))),
        f"sigma 2'de %20 ayrıldıktan sonra bile {r20['blur2'].missed_malignant} malign kitle kaçıyor",
        f"korelasyonu {n3(hard.spearman_uncertainty_subtlety['clean'])} ({n3(hard.spearman_lo['clean'])} ile "
        f"{n3(hard.spearman_hi['clean'])})",
        # density text
        f": n = {low.n:.0f}, malign {low.malignant:.0f}.", f": n = {dense.n:.0f}, malign {dense.malignant:.0f}.",
        f"yalnızca {dense.malignant:.0f} malign kitle",
    ]
    # main table and density table, row by row
    for c, name in NAMES.items():
        x, p, q, b = a[c], r10[c], r20[c], "**" if c == "clean" else ""
        out.append(f"| {name} | {ci(x, 'auroc')} | {ci(x, 'balanced_accuracy')} | {ci(x, 'sensitivity')} | {x.fn:.0f} | {x.fp:.0f} | "
                   f"{n3(x.error_rate)} | {n3(p.kept_error_rate)} | {b}{n3(q.kept_error_rate)}{b} | {b}{rnd(q)}{b} | "
                   f"{q.missed_malignant} |")
        cells = [name]
        for g in ("low", "high"):
            x, q = perf.loc[(c, g)], rev.loc[(c, g, 0.2)]
            flip = "–" if c == "clean" else f"{flips.loc[(c, g)].tp_to_fn}/{flips.loc[(c, g)].clean_tp}"
            cells += [n3(x.auroc), f"{x.fn:.0f}", flip, f"{n3(x.error_rate)} / {n3(q.kept_error_rate)}"]
        out.append("| " + " | ".join(cells) + " |")
    # three examples
    for cond, kind, text in (("clean", "FP", "({p}, {s}): benign kitle, p = {v:.2f}."),
                             ("clean", "FN", "({p}, {s}): malign kitle, p = {v:.2f}."),
                             ("blur2", "FN", "({p}, {s}): malign kitle. Temizde p = {c:.2f} ile zaten kaçıyordu; "
                                             "bulanıklıkta p = {v:.2f}'ye indi.")):
        e = high[(high.condition == cond) & (high.error_type == kind)].iloc[0]
        out.append(text.format(p=e.patient_id, s="sağ" if "_RIGHT_" in e.key else "sol", v=e.p_calibrated,
                               c=pred.loc[(e.key, "clean")].p_calibrated))
    return out


class TestReportNumbers(unittest.TestCase):
    def setUp(self):
        self.text = REPORT.read_text(encoding="utf-8")

    def test_statements_match_csv(self):
        for s in expected():
            with self.subTest(s):
                self.assertIn(s, self.text)

    def test_no_unchecked_number(self):
        rest = self.text
        for s in sorted(expected(), key=len, reverse=True):
            rest = rest.replace(s, "¤", 1)
        for s in FIXED:
            with self.subTest(s):
                self.assertIn(s, rest)
            rest = rest.replace(s, "¤", 1)
        left = [ln.strip() for ln in rest.splitlines() if re.search(r"\d", re.sub(r"`[^`]*`|\]\([^)]*\)", "", ln))]
        # condition names used in running text
        left = [ln for ln in left if re.search(r"\d", re.sub(r"[Ss]igma [12]\b|\b(112|56)'(de|da)\b|%[12]0'(de|da)\b", "", ln))]
        self.assertEqual(left, [])

    def test_wording_matches_csv(self):
        """Claims without a number of their own."""
        diff = table("paired_differences").query("density_group == 'all'")
        shown = {k: set(g[g.difference_shown].condition) for k, g in diff.groupby("measure")}
        self.assertEqual(shown["sensitivity"], set(BAD))
        self.assertEqual(shown["error_rate"], set())
        self.assertEqual(shown["auroc"], {"blur2"})
        rev = table("review").query("density_group == 'all'")
        below = rev[rev.below_random_range]
        self.assertEqual(set(zip(below.condition, below.fraction)), {("blur2", 0.2), ("res112", 0.1)})
        m = rev[rev.primary].iloc[0]
        self.assertEqual((m.condition, m.fraction), ("clean", 0.2))
        self.assertAlmostEqual(m.kept_error_rate, m.random_error_lo, places=12)
        hard = table("hard_cases").set_index("condition")
        self.assertEqual(set(hard.index[hard.auroc_lo > 0.5]), {"blur2", "res112", "res56"})
        self.assertTrue(((hard.spearman_lo < 0) & (hard.spearman_hi > 0)).all())
        high = table("high_confidence_errors")
        pred = table("predictions").set_index("key")
        self.assertEqual(set(high[high.condition.isin(["blur2", "res56"])].error_type), {"FN"})
        self.assertEqual(set(high.groupby("condition").size()), {5})
        for cond, kind, decision in (("clean", "FP", 1), ("clean", "FN", 0), ("blur2", "FN", 0)):
            e = high[(high.condition == cond) & (high.error_type == kind)].sort_values("rank").iloc[0]
            self.assertEqual(e.review_20, 0)
            if cond == "clean":
                self.assertEqual(set(pred.loc[e.key].decision), {decision})
            else:
                self.assertEqual(set(pred.loc[e.key].query("condition in ('clean', 'blur2')").decision), {decision})


if __name__ == "__main__":
    unittest.main()
