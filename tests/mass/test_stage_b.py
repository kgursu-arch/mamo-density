r"""Stage B unit tests (synthetic data only). Run: venv\Scripts\python -m unittest discover -s tests -v"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "mass"))
import mass_decision as md  # noqa: E402
import mass_models as mm  # noqa: E402


def toy(n=92, seed=0):
    r = np.random.default_rng(seed)
    y = r.integers(0, 2, n)
    return y, r.normal(y * 1.0 - 0.3, 1.5)


class TestThresholdAndTemperature(unittest.TestCase):
    def test_threshold_matches_brute_force(self):
        for s in range(20):
            y, z = toy(seed=s)
            p = mm.sigmoid(z)
            u = np.unique(p)
            mids = (u[:-1] + u[1:]) / 2
            ba = np.array([balanced_accuracy_score(y, p >= t) for t in mids])
            best = mids[ba >= ba.max() - 1e-12]
            self.assertEqual(md.choose_threshold(y, p), best[np.argmin(abs(best - 0.5))])

    def test_threshold_tie_closest_to_half(self):
        y, p = np.array([0, 1, 0, 1]), np.array([0.2, 0.3, 0.6, 0.8])
        self.assertAlmostEqual(md.choose_threshold(y, p), 0.7)  # tie: 0.25 vs 0.7 -> 0.7 is closer to 0.5

    def test_calibrated_threshold_gives_same_decisions(self):
        for s in range(20):
            y, z = toy(seed=s)
            p = mm.sigmoid(z)
            t = md.choose_threshold(y, p)
            for T in (0.05, 0.1, 0.4, 1.0, 1.7, 20.0, md.fit_temperature(y, z)):
                np.testing.assert_array_equal(p >= t, z / T >= md.logit(t) / T)
                if T >= 0.1:  # at T = 0.05 probabilities round to 1.0 in float64 and can no longer be compared
                    np.testing.assert_array_equal(p >= t, mm.sigmoid(z / T) >= md.calibrated_threshold(t, T))

    def test_temperature_recovers_known_value(self):
        r = np.random.default_rng(1)
        z = r.normal(0, 2, 200_000)
        y = r.random(len(z)) < mm.sigmoid(z)
        self.assertAlmostEqual(md.fit_temperature(y, 3 * z), 3.0, delta=0.05)


class TestReview(unittest.TestCase):
    def test_counts(self):
        self.assertEqual([md.n_review(177, 0.1), md.n_review(177, 0.2), md.n_review(162, 0.2)], [18, 35, 32])
        u, k = np.random.default_rng(0).random(177), [f"k{i:03d}" for i in range(177)]
        for f, n in ((0.1, 18), (0.2, 35)):
            m = md.select_review(u, k, f)
            self.assertEqual(m.sum(), n)
            self.assertGreaterEqual(u[m].min(), u[~m].max())

    def test_ties_use_key_order(self):
        self.assertEqual(md.select_review([1, 1, 1, 1], ["d", "b", "a", "c"], 0.5).tolist(), [False, True, True, False])


class TestWriteOnce(unittest.TestCase):
    def test_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, a, b in (("x.csv", pd.DataFrame({"a": [1]}), pd.DataFrame({"a": [2]})), ("x.json", {"a": 1}, {"a": 2})):
                p = Path(tmp) / name
                md.write_once(p, a)
                before = p.read_bytes()
                with self.assertRaises(FileExistsError):
                    md.write_once(p, b)
                with self.assertRaises(FileExistsError):
                    md.refuse_existing(p)
                self.assertEqual(p.read_bytes(), before)


class TestDropout(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model, self.x = mm.DropoutHead(), torch.randn(20, mm.N_FEAT)

    def test_off_is_deterministic_and_linear(self):
        a, b = (mm.deterministic_logits(self.model, self.x) for _ in range(2))
        np.testing.assert_array_equal(a, b)
        exp = (self.x @ self.model.fc.weight[0] + self.model.fc.bias).detach().numpy()
        np.testing.assert_allclose(a, exp, atol=1e-5)

    def test_only_dropout_active(self):
        net = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4), torch.nn.Dropout(0.3))
        net.train()
        mm.enable_only_dropout(net)
        self.assertEqual([m.training for m in net], [False, False, True])

    def test_mc_passes(self):
        before = {k: v.clone() for k, v in self.model.state_dict().items()}
        off, state = mm.deterministic_logits(self.model, self.x), torch.get_rng_state()
        a, b, c = mm.mc_probs(self.model, self.x), mm.mc_probs(self.model, self.x), mm.mc_probs(self.model, self.x, seed=1)
        self.assertEqual(a.shape, (30, 20))
        self.assertTrue((a.std(0) > 0).all())
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertFalse(self.model.drop.training)
        np.testing.assert_array_equal(off, mm.deterministic_logits(self.model, self.x))
        for k, v in self.model.state_dict().items():
            self.assertTrue(torch.equal(v, before[k]))


class TestBayes(unittest.TestCase):
    def test_kl_matches_torch_distributions(self):
        torch.manual_seed(0)
        m = mm.BayesLinear().double()
        with torch.no_grad():
            for p in m.parameters():
                p.add_(0.1 * torch.randn_like(p))
        N, kl, sp = torch.distributions.Normal, torch.distributions.kl_divergence, torch.nn.functional.softplus
        exp = kl(N(m.w_mu, sp(m.w_rho)), N(torch.zeros(512).double(), 0.088)).sum() + kl(N(m.b_mu, sp(m.b_rho)), N(torch.zeros(1).double(), 1.0)).sum()
        self.assertAlmostEqual(m.kl().item(), exp.item(), places=8)

    def test_kl_zero_at_prior(self):
        self.assertAlmostEqual(mm.kl_gauss(torch.zeros(5), torch.full((5,), 0.088), 0.088).item(), 0, places=5)

    def test_initial_values(self):
        m = mm.BayesLinear()
        sp = torch.nn.functional.softplus
        self.assertTrue((m.w_mu == 0).all() and (m.b_mu == 0).all())
        np.testing.assert_allclose(sp(m.w_rho).detach(), 0.044, rtol=1e-4)
        np.testing.assert_allclose(sp(m.b_rho).detach(), 0.5, rtol=1e-4)

    def test_draws_seeded_and_shared_across_cases(self):
        m, x = mm.BayesLinear(), torch.randn(6, mm.N_FEAT)
        a = mm.bayes_probs(m, x)
        self.assertEqual(a.shape, (30, 6))
        np.testing.assert_array_equal(a, mm.bayes_probs(m, x))
        np.testing.assert_allclose(a[:, :2], mm.bayes_probs(m, x[:2]), atol=1e-6)  # same weights for any subset


if __name__ == "__main__":
    unittest.main()
