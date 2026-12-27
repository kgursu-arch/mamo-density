"""Split conformal threshold: hand-worked examples. No test-set data is read."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "mass"))
import mass_task2_cal as cal  # noqa: E402


class TestConformalQ(unittest.TestCase):
    def test_score_is_one_minus_true_class_probability(self):
        np.testing.assert_allclose(cal.true_class_score([1, 0], [0.8, 0.3]), [0.2, 0.3])

    def test_rank(self):
        self.assertEqual(cal.conformal_rank(84), 77)  # ceil(76.5)
        self.assertEqual(cal.conformal_rank(9), 9)    # exactly 9, no rounding error
        self.assertEqual(cal.conformal_rank(19), 18)

    def test_q_is_the_kth_smallest_score(self):
        s = np.random.default_rng(0).permutation(np.arange(1, 85) / 100)
        self.assertEqual(cal.conformal_q(s), 0.77)

    def test_too_few_cases_includes_everything(self):
        self.assertEqual(cal.conformal_q([0.1] * 8), 1.0)

    def test_coverage_on_exchangeable_data(self):
        """Average coverage over many simulated cal/test draws is about 77/85 for n = 84."""
        rng = np.random.default_rng(1)
        c = [(rng.random(200) <= cal.conformal_q(rng.random(84))).mean() for _ in range(3000)]
        self.assertAlmostEqual(np.mean(c), 77 / 85, delta=0.004)

    def test_cal_cases(self):
        df = cal.one_per_patient("cal", cal.EXPECTED_CAL)
        self.assertEqual(set(df.split), {"cal"})
        with self.assertRaises(SystemExit):
            cal.one_per_patient("cal", (84, 41))


if __name__ == "__main__":
    unittest.main()
