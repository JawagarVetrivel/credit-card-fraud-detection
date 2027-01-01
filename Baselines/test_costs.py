"""Run python -m unittest -v before the demonstration. No download is needed."""
import unittest
import numpy as np
import pandas as pd
from experiment import choose_threshold, measure, split_by_time


class TestProject(unittest.TestCase):
    def test_f1_money_reversal(self):
        y = np.array([1,1,1,1,1,0,0,0,0])
        amounts = np.array([20,20,20,20,500,40,60,80,90])
        a = measure(y, amounts, np.array([1,1,1,1,0,1,1,0,0]), 0.5, 5)
        b = measure(y, amounts, np.array([0,0,0,0,1,1,1,1,1]), 0.5, 5)
        self.assertEqual(a["saved"], 70)
        self.assertEqual(b["saved"], 480)
        self.assertGreater(a["F1"], b["F1"])

    def test_no_alert_and_ties(self):
        # A rule cannot flag just one of two transactions with equal scores.
        score = np.array([0.7, 0.7])
        y = np.array([1, 0])
        amounts = np.array([2.0, 90.0])
        threshold = choose_threshold(y, amounts, score, 5)
        self.assertGreater(threshold, score.max())
        self.assertEqual(measure(y, amounts, score, threshold, 5)["saved"], 0)
        self.assertEqual(measure(y, amounts, score, 0.5, 5)["saved"], -3)

    def test_threshold_vs_exhaustive_search(self):
        rng = np.random.default_rng(19)
        for _ in range(20):
            y = rng.permutation(np.array([1]*5 + [0]*45))
            s = rng.integers(0, 11, len(y)) / 10
            a = rng.integers(0, 2000, len(y)) / 100
            for c in [1, 5, 10]:
                def savings(t):
                    return round(float(a[(y == 1) & (s >= t)].sum()) - c * int(((y == 0) & (s >= t)).sum()), 2)
                t = choose_threshold(y, a, s, c)
                self.assertEqual(savings(t), max(savings(x) for x in [*s, 2.0]))

    def test_time_boundaries(self):
        frame = pd.DataFrame({"Time": [8,2,4,9,8,7,7,1,3,5]})
        tr, val, te = split_by_time(frame)
        self.assertLess(tr.Time.max(), val.Time.min())
        self.assertLess(val.Time.max(), te.Time.min())
        self.assertEqual(len(tr) + len(val) + len(te), len(frame))


if __name__ == "__main__":
    unittest.main()
