"""Every number in the Task 2 report must match the committed result files (same method as test_report_task1).

1. Each statement below is rebuilt from the CSV/JSON files and must appear in report.md word for word.
2. After removing those statements, any number left in the report must be on the short list of fixed settings.
Run: venv\\Scripts\\python -m unittest tests.mass.test_report_task2
"""
import json
import re
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "mass"))
from mass_decision import select_review  # noqa: E402
from mass_task1_analysis import bootstrap_rows, interval  # noqa: E402

OUT = ROOT / "outputs" / "mass"
RES = OUT / "task2" / "test"
REPORT = ROOT / "report" / "mass" / "task2" / "report.md"
COND = {"clean": "Temiz", "blur2": "Sigma 2"}
MODEL = {"deterministic": "Deterministik", "mc_dropout": "MC Dropout", "bayes": "Bayes"}
GROUP = {"all": "Tümü", "low": "Düşük", "high": "Yüksek"}

# Settings and names from LOCKED_RULES.md, not results. Removed once each, in this order. "¤" = already checked.
FIXED = [
    "# Görev 2:", "En belirsiz %20 (", "(bölüm 3)", "%90 hedefli", "## 1.", "Görev 1 ile", "ResNet-18",
    "Gaussian blur sigma 2", "dropout (0.3)", "dropout açık 30 geçişin", "30 ağırlık örneğinin", "olasılık 0.5 iken",
    "En yüksek %20", "1000 rastgele ayırmanın %2.5–97.5 aralığının", "temiz + %20'dir", "2000 tekrarlı", "skor 1 − p(",
    "## 2.", "| AUROC (%95 GA) | Dengeli doğruluk (%95 GA) | Brier (%95 GA) ¤",
    "Hata, %20 | Rastgele %20 | Kaçan, %20", '"Hata, %20" ve "Kaçan, %20"', "GA'ların hiçbiri 0'ı içermiyor", "## 3.",
    "model 0.5 civarındaki", "Entropi 0.5 civarını", "## 4.", "| Kapsama (%95 GA) |", "q ≥ 0.5 olduğu", "%90 güvencesi",
    "## 5.", "**Şekil 1.**", "## 6.", "%82–97", "Aşama 1 teslim",
]


def table(name: str) -> pd.DataFrame:
    return pd.read_csv(RES / f"{name}.csv")


def n3(v) -> str:
    return f"{v:.3f}".replace("-", "−")


def ci(x, k) -> str:
    return f"{x[k]:.3f} ({x[k + '_lo']:.3f}–{x[k + '_hi']:.3f})"


class Results:
    def __init__(self):
        self.perf = table("performance").set_index(["condition", "model", "density_group"])
        self.rev = table("review").set_index(["condition", "model", "uncertainty", "density_group"])
        self.conf = table("conformal").set_index(["condition", "model", "density_group"])
        self.conf_diff = table("conformal_differences").set_index(["model", "density_group", "measure"])
        self.method = table("method_differences").set_index(["condition", "model_a", "model_b", "measure"])
        self.blur = table("blur_differences").set_index(["model", "density_group", "measure"])
        self.corr = table("entropy_correlation").set_index(["condition", "model_a", "model_b"])
        self.ex = table("examples").set_index("example")
        self.pred = table("predictions")
        self.lock = json.loads((OUT / "training" / "locked_values.json").read_text(encoding="utf-8"))
        self.q = json.loads((OUT / "task2" / "conformal_q.json").read_text(encoding="utf-8"))
        self.split = pd.read_csv(ROOT / "splits" / "mass" / "split.csv")

        self.missed = self.missed_after_review()

    def missed_after_review(self):
        """Post-hoc check: {(condition, a, b): (difference, lo, hi)} in missed malignant left after the entropy review."""
        out = {}
        for c in COND:
            g = {m: self.cases(c, m) for m in MODEL}
            base = g["deterministic"]
            fn = {m: ((x.label == 1) & (x.decision == 0)).values for m, x in g.items()}
            left = {m: [] for m in MODEL}
            for i in bootstrap_rows(base.patient_id):
                for m, x in g.items():
                    rev = select_review(x.entropy.values[i], x.index.values[i], 0.2)
                    left[m].append(int((fn[m][i] & ~rev).sum()))
            point = {m: int((fn[m] & (x.review_entropy_20 == 0).values).sum()) for m, x in g.items()}
            for a, b in (("mc_dropout", "deterministic"), ("bayes", "deterministic"), ("bayes", "mc_dropout")):
                out[c, a, b] = (point[a] - point[b], *interval(np.subtract(left[a], left[b]))[:2])
        return out

    def cases(self, cond, model):
        return self.pred[(self.pred.condition == cond) & (self.pred.model == model)].set_index("key").sort_index()

    def caught(self, cond, model):
        """(errors sent to review, of which missed malignant)"""
        g = self.cases(cond, model)
        e = g[(g.review_entropy_20 == 1) & (g.decision != g.label)]
        return len(e), int(e.label.sum())

    def mc_with_deterministic_threshold(self):
        """Post-hoc check quoted in the report: (error, error after the same entropy review)."""
        g = self.cases("clean", "mc_dropout")
        err = (g.p >= self.lock["models"]["deterministic"]["threshold"]).astype(int) != g.label
        return err.mean(), err[g.review_entropy_20 == 0].mean()

    def bayes_val(self, t):
        v = pd.read_csv(OUT / "training" / "val_predictions.csv")
        d, y = v.p_bayes_beta1 >= t, v.label == 1
        return (d[y].mean() + (~d[~y]).mean()) / 2, d[y].mean()


def other_bayes_threshold(v: pd.DataFrame) -> float:
    """Candidate threshold (midpoint) closest to 0.513, the value given in report_notes.md."""
    u = np.unique(v.p_bayes_beta1)
    mid = (u[:-1] + u[1:]) / 2
    return float(mid[np.abs(mid - 0.513).argmin()])


def expected(r: Results) -> list:
    e = {(c, m): r.rev.loc[(c, m, "entropy", "all")] for c in COND for m in MODEL}
    p = {(c, m): r.perf.loc[(c, m, "all")] for c in COND for m in r.pred.model.unique()}
    cf = {(c, g): r.conf.loc[(c, "deterministic", g)] for c in COND for g in GROUP}
    mc, det, ba = (e["clean", m] for m in ("mc_dropout", "deterministic", "bayes"))
    n, mal = int(p["clean", "bayes"].n), int(p["clean", "bayes"].malignant)
    cov, size = (r.conf_diff.loc[("deterministic", "all", k)] for k in ("coverage", "mean_set_size"))
    thr = [r.lock["models"][m]["threshold"] for m in ("deterministic", "mc_dropout", "bayes_beta1")]
    val = pd.read_csv(OUT / "training" / "val_predictions.csv")
    t2 = other_bayes_threshold(val)
    (ba1, se1), (ba2, se2) = r.bayes_val(thr[2]), r.bayes_val(t2)
    ph0, ph1 = r.mc_with_deterministic_threshold()
    a, b = r.cases("clean", "deterministic"), r.cases("blur2", "deterministic")
    lost = int(((a.conformal_covered == 1) & (b.conformal_covered == 0)).sum())
    won = int(((a.conformal_covered == 0) & (b.conformal_covered == 1)).sum())
    kept = {m: r.method.loc[("clean", m, "deterministic", "kept_error_rate_entropy20")] for m in ("mc_dropout", "bayes")}
    ea = r.method.loc[("clean", "mc_dropout", "deterministic", "error_detection_auroc_entropy")]
    drop = [r.blur.loc[(m, "all", "auroc")].difference for m in MODEL]
    missed = [e["blur2", m].missed_malignant for m in MODEL]
    mcc = [r.conf.loc[(c, "mc_dropout", "all")].coverage for c in COND]
    n_mc, fn_mc = r.caught("clean", "mc_dropout")
    n_ba, fn_ba = r.caught("clean", "bayes")
    assert fn_mc == 0 and fn_ba == n_ba  # "all false alarms" / "all missed malignant"
    xa, xb, xc = (r.ex.loc[k] for k in ("a_error_caught_by_review", "b_confident_error", "c_conformal_set_changed"))
    side = {k: "sağ" if "_RIGHT_" in x.key else "sol" for k, x in (("a", xa), ("b", xb), ("c", xc))}

    def rnd(x):
        return f"{n3(x.random_error_lo)}–{n3(x.random_error_hi)}"

    def d(x):
        return f"{n3(x.difference)} ({n3(x.lo)} ile {n3(x.hi)})"

    out = [
        # opening
        f"({mc.reviewed} vaka)",
        f"hata {n3(mc.error_rate_without_review)}'ten {n3(mc.kept_error_rate)}'e indi, rastgele aralık {rnd(mc)}",
        f"yakaladığı {n_mc} hatanın hepsi yanlış alarmdı, kaçan malign sayısı azalmadı "
        f"({mc.missed_without_review} → {mc.missed_malignant})", f"deterministik modelinkinden ({n3(det.kept_error_rate)})",
        f"temizde vakaların {n3(cf['clean', 'all'].coverage)}'unu kapsadı, ama {n} vakanın {cf['clean', 'all'].both}'ünde",
        f"kapsama {n3(cf['blur2', 'all'].coverage)}'a düştü (fark {n3(cov.difference)}, ",
        f"GA {n3(cov.lo)} ile {n3(cov.hi)})",
        f"({n3(ea.a)}'e karşı {n3(ea.b)}; fark {n3(ea.difference)}, %95 güven aralığı (GA) {n3(ea.lo)} ile {n3(ea.hi)})",
        # methods
        f"kalibrasyonda {r.q['n_cal']}, resmi testte {n} vaka ({mal} malign)",
        f"(sırasıyla {thr[0]:.3f}, {thr[1]:.3f} ve {thr[2]:.3f})",
        f"{r.q['n_cal']} kalibrasyon skorunun küçükten büyüğe {r.q['rank']}'ncisi: q = {r.q['q']['deterministic']:.3f}",
        # results
        f"| Kaçan malign /{mal} | Yanlış alarm /{n - mal} |",
        f"deterministik {n3(drop[0])}, MC Dropout {n3(drop[1])}, Bayes {n3(drop[2])};",
        f"en düşük hata {n3(ba.error_rate_without_review)} ile Bayes'te, ama {mal} malign kitlenin {ba.missed_without_review}'sini "
        f"kaçırdı; deterministik {det.missed_without_review}, MC Dropout {mc.missed_without_review} kaçırdı",
        f"yüksek eşiğiyle ({thr[2]:.3f})", f"{t2:.3f} neredeyse aynı dengeli doğruluğu veriyordu ({ba2:.3f}'ya karşı {ba1:.3f}), "
        f"duyarlılık ise {se1:.3f} yerine {se2:.3f} oluyordu",
        # review
        f"MC Dropout − deterministik {d(kept['mc_dropout'])}, Bayes − deterministik {d(kept['bayes'])}",
        f"(Spearman {r.corr.loc[('clean', 'mc_dropout', 'deterministic')].spearman_entropy:.3f})",
        f"düşük karar eşiğinden ({thr[1]:.3f})",
        f"hata {n3(ph0)}'tan {n3(ph1)}'ye iniyor, yani deterministiğe ({n3(det.error_rate_without_review)} → "
        f"{n3(det.kept_error_rate)})",
        f"({n3(ea.a)}'e karşı {n3(ea.b)}; fark {n3(ea.difference)}, {n3(ea.lo)} ile {n3(ea.hi)})",
        "temizde MC Dropout − deterministik {}, Bayes − deterministik {}, Bayes − MC Dropout {}; tam sınırda).".format(
            *("{} ({} ile {})".format(*(f"{v:.0f}".replace("-", "−") for v in r.missed["clean", a, b]))
              for a, b in (("mc_dropout", "deterministic"), ("bayes", "deterministic"), ("bayes", "mc_dropout")))).replace(
            "); tam", "; tam"),
        f"yakalanan {n_ba} hatanın hepsi kaçan maligndi ({ba.missed_without_review} → {ba.missed_malignant})",
        f"kalan hata {n3(e['blur2', 'mc_dropout'].kept_error_rate)}, rastgele {rnd(e['blur2', 'mc_dropout'])}",
        f"({n3(e['blur2', 'deterministic'].kept_error_rate)}; {rnd(e['blur2', 'deterministic'])})",
        f"üç yöntemde {min(missed)}–{max(missed)} malign kitle kaçıyor",
        # conformal
        f"ortalama küme {cf['clean', 'all'].mean_set_size:.2f}'den {cf['blur2', 'all'].mean_set_size:.2f}'ya indi "
        f"(fark {n3(size.difference)}, {n3(size.lo)} ile {n3(size.hi)})",
        f"{{malign}} kümesi {cf['clean', 'all'].only_malignant}'tan {cf['blur2', 'all'].only_malignant}'e düştü, "
        f"{{benign}} {cf['clean', 'all'].only_benign}'dan {cf['blur2', 'all'].only_benign}'a çıktı",
        f"kapsama {n3(mcc[0])}'den {n3(mcc[1])}'e indi",
        # examples
        f"({xa.patient_id}, {side['a']}): p = {n3(xa.p_clean)}, yanlış alarm.",
        f"({xb.patient_id}, {side['b']}): p = {n3(xb.p_clean)}, yanlış alarm.",
        f"({xc.patient_id}, {side['c']}): bulanıklıkta p {n3(xc.p_clean)}'ten {n3(xc.p_blur2)}'ye, küme "
        f"{xc.set_clean}'den {xc.set_blur2}'e geçti",
        f"toplam {int(xc.cases_with_changed_set)} vaka var; testin genelinde {lost} vaka gerçek sınıfını kümeden kaybetti, "
        f"{won} vaka kazandı",
        # limitations
        f"küçük ({r.q['n_cal']})", f"{n} vakada kapsama", f"aynı {(r.split.split == 'val').sum()} val kitlesinden",
    ]
    for (c, m), v in e.items():
        x, bold = p[c, m], "**" if v.below_random_range else ""
        out.append(f"| {COND[c]} | {MODEL[m]} | {ci(x, 'auroc')} | {ci(x, 'balanced_accuracy')} | {ci(x, 'brier')} | {x.fn:.0f} | "
                   f"{x.fp:.0f} | {n3(x.error_rate)} | {bold}{n3(v.kept_error_rate)}{bold} | {rnd(v)} | {v.missed_malignant} |")
    for c in COND:
        x = p[c, "deterministic_calibrated"]
        out.append(f"| {COND[c]} | Deterministik (kalibre) | {ci(x, 'auroc')} | {ci(x, 'balanced_accuracy')} | {ci(x, 'brier')} | "
                   f"{x.fn:.0f} | {x.fp:.0f} | {n3(x.error_rate)} | – | – | – |")
    for (c, g), x in cf.items():
        out.append(f"| {COND[c]} | {GROUP[g]} | {x.n} ({x.malignant}) | {ci(x, 'coverage')} | {x.mean_set_size:.2f} | "
                   f"{x.only_benign} | {x.only_malignant} | {x.both} | {x['empty']} |")
    return out


class TestReportNumbers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = Results()
        cls.expected = expected(cls.r)

    def setUp(self):
        self.text = REPORT.read_text(encoding="utf-8")

    def test_statements_match_csv(self):
        for s in self.expected:
            with self.subTest(s):
                self.assertIn(s, self.text)

    def test_no_unchecked_number(self):
        rest = self.text
        for s in sorted(self.expected, key=len, reverse=True):
            rest = rest.replace(s, "¤", 1)
        for s in FIXED:
            s = s if s in rest or not s.endswith("(") else s[:-1] + "¤"
            with self.subTest(s):
                self.assertIn(s, rest)
            rest = rest.replace(s, "¤", 1)
        left = [ln.strip() for ln in rest.splitlines() if re.search(r"\d", re.sub(r"`[^`]*`|\]\([^)]*\)", "", ln))]
        self.assertEqual(left, [])

    def test_wording_matches_csv(self):
        """Claims without a number of their own."""
        r = self.r
        rev = table("review").query("density_group == 'all'")
        ent = rev[rev.uncertainty == "entropy"]
        below = ent[ent.below_random_range]
        self.assertEqual(set(zip(below.condition, below.model)), {("clean", "mc_dropout"), ("blur2", "deterministic")})
        for m in ("deterministic", "bayes"):  # exactly on the lower bound
            x = r.rev.loc[("clean", m, "entropy", "all")]
            self.assertAlmostEqual(x.kept_error_rate, x.random_error_lo, places=12)
        for u in ("threshold_distance", "std"):
            self.assertFalse(r.rev.loc[("clean", "mc_dropout", u, "all")].below_random_range)
        md = table("method_differences")
        self.assertFalse(md[md.measure == "auroc"].difference_shown.any())
        self.assertFalse(md[md.measure == "kept_error_rate_entropy20"].difference_shown.any())
        for m in MODEL:
            self.assertTrue(r.blur.loc[(m, "all", "auroc")].difference_shown)
        for diff, lo, hi in r.missed.values():  # no difference shown in missed malignant after review
            self.assertTrue(lo <= 0 <= hi)
        self.assertEqual(r.missed["clean", "bayes", "mc_dropout"][1], 0)  # "tam sınırda"
        shown = md[(md.measure == "error_detection_auroc_entropy") & md.difference_shown]
        self.assertEqual(list(zip(shown.condition, shown.model_a, shown.model_b)), [("clean", "mc_dropout", "deterministic")])
        self.assertIn("**Test sonrası, keşif amaçlı (kilitli analizde yok).**", self.text)
        self.assertEqual(r.perf.xs("all", level="density_group").loc["clean"].loc[list(MODEL)].error_rate.idxmin(), "bayes")
        self.assertTrue((table("conformal")["empty"] == 0).all())
        self.assertGreaterEqual(r.q["q"]["deterministic"], 0.5)
        for k in ("coverage", "mean_set_size"):
            self.assertTrue(r.conf_diff.loc[("deterministic", "all", k)].difference_shown)
        self.assertEqual(r.ex.label.tolist(), [0, 0, 0])
        self.assertEqual(set(r.ex.model), {"deterministic"})
        self.assertEqual(r.ex.loc["a_error_caught_by_review", "review_entropy_20"], 1)
        self.assertEqual(r.ex.loc["b_confident_error", "review_entropy_20"], 0)


if __name__ == "__main__":
    unittest.main()
