"""Task 2 evaluation tests: small examples worked out by hand. No test-set data is read."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "mass"))
import mass_task2 as t2  # noqa: E402
import mass_task2_analysis as an  # noqa: E402
from mass_common import OUT_DIR  # noqa: E402
from mass_task1 import check_locked  # noqa: E402

# Ten patients, threshold 0.5, malignant a-e. Clean errors: d, e (missed), j (false alarm).
# Entropy top 2 of 10 in clean: d (0.49) and f (0.48).
KEYS = list("abcdefghij")
Y = [1] * 5 + [0] * 5
CLEAN = [0.9, 0.8, 0.7, 0.49, 0.12, 0.48, 0.2, 0.15, 0.04, 0.95]
BLUR2 = [0.9, 0.3, 0.7, 0.49, 0.12, 0.48, 0.2, 0.15, 0.04, 0.70]
Q = {"deterministic": 0.6, "mc_dropout": 0.45}


def toy(clean=CLEAN):
    df = pd.DataFrame({"key": KEYS, "patient_id": [f"p{k}" for k in KEYS], "label": Y,
                       "density_group": ["low", "high"] * 5, "subtlety": [5, 4, 3, 2, 1] * 2})
    out = []
    for c, p in (("clean", clean), ("blur2", BLUR2)):
        for m in an.MODELS:
            std = np.linspace(0.01, 0.1, 10) if m in ("mc_dropout", "bayes") else np.nan
            out.append(t2.rows(df, c, m, p, std, 0.5, Q))
    return pd.concat(out, ignore_index=True)


def one(df, **kw):
    for k, v in kw.items():
        df = df[df[k] == v]
    assert len(df) == 1, (kw, len(df))
    return df.iloc[0]


class TestToy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = an.analyze(toy(), Q, n_boot=200)

    def test_entropy(self):
        np.testing.assert_allclose(an.entropy([0.5, 0.0, 1.0]), [np.log(2), 0, 0], atol=1e-15)
        self.assertAlmostEqual(an.entropy([0.2])[0], -(0.2 * np.log(0.2) + 0.8 * np.log(0.8)))

    def test_performance(self):
        for c, p in (("clean", CLEAN), ("blur2", BLUR2)):
            a = one(self.r["performance"], condition=c, model="bayes", density_group="all")
            self.assertAlmostEqual(a.auroc, roc_auc_score(Y, p))
            self.assertAlmostEqual(a.brier, brier_score_loss(Y, p))
            self.assertLessEqual(a.brier_lo, a.brier_hi)
        a = one(self.r["performance"], condition="clean", model="bayes", density_group="all")
        self.assertEqual([a.tp, a.fn, a.tn, a.fp], [3, 2, 4, 1])

    def test_review(self):
        a = one(self.r["review"], condition="clean", model="deterministic", uncertainty="entropy", density_group="all")
        self.assertEqual([a.reviewed, a.kept_errors, a.missed_malignant, a.reviewed_that_are_errors], [2, 2, 1, 1])
        self.assertAlmostEqual(a.kept_error_rate, 2 / 8)
        self.assertTrue(a.primary)
        # std ranks i and j highest: j is the only error among them
        a = one(self.r["review"], condition="clean", model="mc_dropout", uncertainty="std", density_group="all")
        self.assertEqual([a.kept_errors, a.reviewed_that_are_errors], [2, 1])
        self.assertEqual(int(self.r["review"].primary.sum()), 3)

    def test_conformal_q_above_half(self):
        # q = 0.6: benign enters when p <= 0.6, malignant when p >= 0.4
        a = one(self.r["conformal"], condition="clean", model="deterministic", density_group="all")
        self.assertEqual([a.only_benign, a.only_malignant, a.both, a["empty"]], [4, 4, 2, 0])
        self.assertEqual(a.covered, 8)  # e and j are not covered
        self.assertAlmostEqual(a.mean_set_size, 1.2)

    def test_conformal_q_below_half_gives_empty_sets(self):
        a = one(self.r["conformal"], condition="clean", model="mc_dropout", density_group="all")
        self.assertEqual([a.only_benign, a.only_malignant, a.both, a["empty"]], [4, 4, 0, 2])
        self.assertEqual(a.covered, 6)  # d and f are empty, e and j are wrong

    def test_groups_add_up(self):
        for name, cols in (("conformal", ["n", "covered", "only_benign", "only_malignant", "both", "empty"]),
                           ("performance", ["n", "malignant", "tp", "fn", "tn", "fp"])):
            for _, g in self.r[name].groupby(["condition", "model"]):
                s = g.set_index("density_group")[cols]
                self.assertEqual((s.loc["low"] + s.loc["high"]).tolist(), s.loc["all"].tolist())

    def test_identical_models_have_zero_difference(self):
        d = self.r["method_differences"]
        self.assertTrue((d[["difference", "lo", "hi"]].fillna(0) == 0).all().all())
        self.assertFalse(d.difference_shown.any())

    def test_examples(self):
        e = self.r["examples"].set_index("example")
        self.assertEqual(e.loc["a_error_caught_by_review", "key"], "d")
        self.assertEqual(e.loc["b_confident_error", "key"], "j")  # 0.95 is further from 0.5 than 0.12
        c = e.loc["c_conformal_set_changed"]
        self.assertEqual([c.key, c.set_clean, c.set_blur2, c.cases_with_changed_set], ["b", "{malign}", "{benign}", 1])

    def test_no_errors_leaves_examples_empty(self):
        p = [0.9] * 5 + [0.1] * 5
        pred = toy(p)
        pred = pd.concat([pred[pred.condition == "clean"], pred[pred.condition == "clean"].assign(condition="blur2")])
        e = an.analyze(pred, Q, n_boot=5)["examples"]
        self.assertEqual(len(e), 3)
        self.assertNotIn("key", e)


class TestGuards(unittest.TestCase):
    def test_confirmation(self):
        r = subprocess.run([sys.executable, str(ROOT / "src/mass/mass_task2.py"), "--split", "test"],
                           capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--confirm-test", r.stderr)

    def test_changed_q_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "q.json"
            v = json.loads(t2.Q_PATH.read_text(encoding="utf-8"))
            v["q"]["deterministic"] += 1e-9
            p.write_text(json.dumps(v), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "conformal_q"):
                t2.load_q(p)

    def test_review_count(self):
        self.assertEqual(an.n_review(162, an.FRACTION), 32)

    @unittest.skipUnless((ROOT / "data" / "mass" / "checkpoints" / "deterministic.npz").exists(), "model weights not built")
    def test_models_match_training_output(self):
        """Loading the saved weights gives the val probabilities stored at training time (all 92 val lesions)."""
        saved = pd.read_csv(OUT_DIR / "training" / "val_predictions.csv")
        locked = check_locked()
        det, mean, std = t2.load_deterministic(locked)
        bayes, b_mean, b_std = t2.load_bayes(locked)
        mc = t2.mm.mc_probs(det, t2.scaled("clean", saved.key, mean, std))
        ba = t2.mm.bayes_probs(bayes, t2.scaled("clean", saved.key, b_mean, b_std))
        for got, col in ((mc.mean(0), "p_mc_dropout"), (mc.std(0), "std_mc_dropout"),
                         (ba.mean(0), "p_bayes_beta1"), (ba.std(0), "std_bayes_beta1")):
            np.testing.assert_allclose(got, saved[col], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
