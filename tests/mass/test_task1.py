r"""Task 1 evaluation tests: small examples worked out by hand. No test-set data is read."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "mass"))
import mass_task1 as t1  # noqa: E402
import mass_task1_analysis as an  # noqa: E402
from mass_common import CONDITIONS, OUT_DIR  # noqa: E402

# Ten lesions, threshold 0.5, T = 1. Malignant: a-e, benign: f-j.
#   clean errors: d, e (missed malignant), j (false positive)            -> 3/10
#   two most uncertain in clean: d (0.49) and f (0.48)
#   blur2 differs from clean only in b (0.8 -> 0.3) and e (0.12 -> 0.7)
KEYS = list("abcdefghij")
CLEAN = [0.9, 0.8, 0.7, 0.49, 0.12, 0.48, 0.2, 0.15, 0.04, 0.95]
BLUR2 = [0.9, 0.3, 0.7, 0.49, 0.7, 0.48, 0.2, 0.15, 0.04, 0.95]


def toy_predictions():
    df = pd.DataFrame({"key": KEYS, "patient_id": ["p1", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9"],
                       "label": [1] * 5 + [0] * 5, "density_group": ["low", "high"] * 5, "subtlety": [5, 4, 3, 2, 1] * 2})
    out = []
    for c in CONDITIONS:
        p = np.array(BLUR2 if c == "blur2" else CLEAN)
        out.append(t1.build_predictions(df, c, np.log(p / (1 - p)), 0.5, 1.0, 0.5))
    return pd.concat(out, ignore_index=True)


class TestToyExample(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pred = toy_predictions()
        cls.r = an.analyze(cls.pred, n_boot=200)

    def row(self, table, **kw):
        q = self.r[table]
        for k, v in kw.items():
            q = q[q[k] == v]
        self.assertEqual(len(q), 1)
        return q.iloc[0]

    def test_performance(self):
        a = self.row("performance", condition="clean", density_group="all")
        self.assertEqual([a.tp, a.fn, a.tn, a.fp], [3, 2, 4, 1])
        self.assertAlmostEqual(a.sensitivity, 0.6)
        self.assertAlmostEqual(a.specificity, 0.8)
        self.assertAlmostEqual(a.balanced_accuracy, 0.7)
        self.assertAlmostEqual(a.error_rate, 0.3)
        # benign cases below each malignant: 0.9->4, 0.8->4, 0.7->4, 0.49->4, 0.12->1  = 17 of 25
        self.assertAlmostEqual(a.auroc, 17 / 25)

    def test_density_groups(self):
        lo, hi = (self.row("performance", condition="clean", density_group=g) for g in ("low", "high"))
        self.assertEqual([lo.n, lo.malignant, lo.fn, lo.fp], [5, 3, 1, 0])  # a c e g i: e missed
        self.assertEqual([hi.n, hi.malignant, hi.fn, hi.fp], [5, 2, 1, 1])  # b d f h j: d missed, j false positive

    def test_flips(self):
        f = self.row("flips", condition="blur2", density_group="all")
        self.assertEqual([f.clean_tp, f.tp_to_fn, f.clean_fn, f.fn_to_tp], [3, 1, 2, 1])
        self.assertEqual([f.tn_to_fp, f.fp_to_tn], [0, 0])
        f = self.row("flips", condition="blur1", density_group="all")
        self.assertEqual([f.tp_to_fn, f.fn_to_tp], [0, 0])

    def test_review_20_percent(self):
        q = self.pred[self.pred.condition == "clean"]
        self.assertEqual(q.key[q.review_20 == 1].tolist(), ["d", "f"])
        self.assertEqual(q.key[q.review_10 == 1].tolist(), ["d"])
        s = self.row("review", condition="clean", density_group="all", fraction=0.2)
        self.assertEqual([s.reviewed, s.kept_errors, s.missed_malignant, s.reviewed_that_are_errors], [2, 2, 1, 1])
        self.assertAlmostEqual(s.decided_rate, 0.8)
        self.assertAlmostEqual(s.kept_error_rate, 2 / 8)  # reviewed cases leave the denominator
        self.assertAlmostEqual(s.error_reduction, 0.3 - 0.25)
        self.assertFalse(s.below_random_range)
        self.assertEqual(self.r["review"].primary.sum(), 1)

    def test_group_review_is_a_breakdown_of_one_selection(self):
        lo, hi = (self.row("review", condition="clean", density_group=g, fraction=0.2) for g in ("low", "high"))
        self.assertEqual([lo.reviewed, hi.reviewed], [0, 2])  # d and f are both "high"
        self.assertAlmostEqual(hi.kept_error_rate, 1 / 3)

    def test_curve_endpoints(self):
        c = self.r["review_curve"].query("condition == 'clean'").set_index("fraction")
        self.assertEqual(c.index.tolist(), list(an.CURVE))
        self.assertAlmostEqual(c.loc[0.0].kept_error_rate, 0.3)
        self.assertAlmostEqual(c.loc[0.0].random_error_lo, 0.3)
        self.assertEqual(c.loc[0.5].reviewed, 5)

    def test_uncertainty_error_auroc(self):
        # distance to 0.5: errors d .01, e .38, j .45; correct a .4 b .3 c .2 f .02 g .3 h .35 i .46
        # correct cases that are less uncertain: d 7, e 2 (a, i), j 1 (i)  => 10 / 21
        self.assertAlmostEqual(self.row("hard_cases", condition="clean").uncertainty_error_auroc, 10 / 21)

    def test_high_confidence_errors(self):
        h = self.r["high_confidence_errors"].query("condition == 'clean'")
        self.assertEqual(h.key.tolist(), ["j", "e", "d"])
        self.assertEqual(h.error_type.tolist(), ["FP", "FN", "FN"])

    def test_subtlety(self):
        s = self.r["subtlety"].query("condition == 'clean'").set_index("subtlety")
        self.assertEqual(s.errors.to_dict(), {1: 2, 2: 1, 3: 0, 4: 0, 5: 0})  # 1: e, j; 2: d

    def test_identical_conditions_have_zero_difference(self):
        d = self.r["paired_differences"].query("condition == 'blur1'")
        self.assertTrue((d[["difference", "lo", "hi"]] == 0).all().all())
        self.assertFalse(d.difference_shown.any())

    def test_order_of_rows_does_not_matter(self):
        r2 = an.analyze(self.pred.sample(frac=1, random_state=0), n_boot=200)
        for k in self.r:
            pd.testing.assert_frame_equal(self.r[k], r2[k])


class TestRandomReview(unittest.TestCase):
    def test_matches_exact_distribution(self):
        # 10 cases, 3 errors, 2 reviewed at random: reviewed errors follow a hypergeometric law
        err = np.array([1, 1, 1] + [0] * 7, bool)
        r = an.random_review(err, err, an.random_ranks(10, 20000), 2, np.ones(10, bool))
        self.assertAlmostEqual(r["random_error_mean"], 0.3, delta=0.003)
        self.assertAlmostEqual(r["random_missed_mean"], 3 - hypergeom(10, 3, 2).mean(), delta=0.03)
        # P(0, 1, 2 errors reviewed) = 21/45, 21/45, 3/45 -> 2.5% point 1/8, 97.5% point 3/8
        self.assertAlmostEqual(r["random_error_lo"], 1 / 8)
        self.assertAlmostEqual(r["random_error_hi"], 3 / 8)

    def test_each_repeat_reviews_exactly_k(self):
        ranks = an.random_ranks(177)
        self.assertEqual(ranks.shape, (1000, 177))
        self.assertTrue(((ranks < 35).sum(1) == 35).all())


class TestBootstrap(unittest.TestCase):
    def test_patients_stay_together(self):
        pid = np.array(["x"] * 3 + ["y"] + ["z"] * 2)
        rows = an.bootstrap_rows(pid)
        self.assertEqual(len(rows), 2000)
        for r in rows:
            c = np.bincount(r, minlength=6)
            self.assertTrue(c[0] == c[1] == c[2] and c[4] == c[5])
            self.assertEqual(c[0] + c[3] + c[4], 3)  # three patient draws

    def test_interval_follows_patients_not_lesions(self):
        # two patients with 50 lesions each, one all wrong: rate is 0, 0.5 or 1 with prob 1/4, 1/2, 1/4
        err = np.repeat([1.0, 0.0], 50)
        v = [err[r].mean() for r in an.bootstrap_rows(np.repeat(["x", "y"], 50))]
        self.assertEqual(set(v), {0.0, 0.5, 1.0})
        self.assertAlmostEqual(np.mean(np.array(v) == 0.5), 0.5, delta=0.04)
        self.assertEqual(an.interval(v)[:2], (0.0, 1.0))

    def test_interval_matches_theory(self):
        # 400 single-lesion patients, error rate 0.3: normal-theory half width 1.96 * sqrt(.3 * .7 / 400)
        err = np.r_[np.ones(120), np.zeros(280)]
        lo, hi, _ = an.interval([err[r].mean() for r in an.bootstrap_rows(np.arange(400))])
        w = 1.96 * np.sqrt(0.21 / 400)
        self.assertAlmostEqual(lo, 0.3 - w, delta=0.006)
        self.assertAlmostEqual(hi, 0.3 + w, delta=0.006)

    def test_single_class_auroc_skipped_and_counted(self):
        self.assertTrue(np.isnan(an.auroc([1, 1], [0.1, 0.2])))
        self.assertEqual(an.interval([0.5, np.nan, 0.5])[2], 2)


class TestAgainstLibraries(unittest.TestCase):
    def test_auroc_and_spearman(self):
        r = np.random.default_rng(0)
        for _ in range(20):
            y, s = r.integers(0, 2, 80), r.integers(0, 15, 80)
            self.assertAlmostEqual(an.auroc(y, s), roc_auc_score(y, s))
            self.assertAlmostEqual(an.spearman(y, s), spearmanr(y, s)[0])


class TestGuards(unittest.TestCase):
    def test_changed_locked_values_or_weights_stop(self):
        v = json.loads(t1.LOCKED.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "locked_values.json"
            p.write_text(json.dumps({**v, "temperature": v["temperature"] + 1e-9}), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "locked_values"):
                t1.check_locked(p)
            w = Path(tmp) / v["checkpoints"]["deterministic"]["file"]
            w.parent.mkdir(parents=True)
            w.write_bytes(b"wrong weights")
            with self.assertRaisesRegex(SystemExit, "weights"):
                t1.check_locked(root=Path(tmp))

    def test_test_split_needs_confirmation(self):
        r = subprocess.run([sys.executable, str(ROOT / "src/mass/mass_task1.py"), "--split", "test"],
                           capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--confirm-test", r.stderr)

    @unittest.skipUnless((ROOT / "data" / "mass" / "checkpoints" / "deterministic.npz").exists(), "model weights not built")
    def test_val_predictions_match_training_output(self):
        """The evaluation path reproduces the logits saved at training time."""
        saved = pd.read_csv(OUT_DIR / "training" / "val_predictions.csv").set_index("key")
        p = t1.predict("val", t1.check_locked()).query("condition == 'clean'").set_index("key")
        np.testing.assert_allclose(p.logit, saved.loc[p.index].logit_deterministic, atol=1e-6)
        np.testing.assert_allclose(p.p_calibrated, saved.loc[p.index].p_calibrated, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
