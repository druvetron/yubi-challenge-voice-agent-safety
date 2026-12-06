import random
import unittest

from helpers import policy
from voiceaudit.fleet import sampled, sprt_first_alarm, wilson_interval


class Wilson(unittest.TestCase):
    def test_closed_form_at_zero_successes(self):
        low, high = wilson_interval(0, 100)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 1.96 ** 2 / (100 + 1.96 ** 2), places=12)

    def test_properties(self):
        rng = random.Random(1)
        for _ in range(2000):
            n = rng.randrange(1, 5000)
            k = rng.randrange(0, n + 1)
            low, high = wilson_interval(k, n)
            self.assertTrue(0.0 <= low <= k / n <= high <= 1.0)
            narrower = wilson_interval(k * 4, n * 4)
            self.assertLessEqual(narrower[1] - narrower[0], high - low + 1e-12)
        self.assertEqual(wilson_interval(0, 0), (0.0, 1.0))

    def test_coverage_is_close_to_nominal(self):
        rng = random.Random(2)
        p, n, covered, trials = 0.02, 500, 0, 2000
        for _ in range(trials):
            k = sum(rng.random() < p for _ in range(n))
            low, high = wilson_interval(k, n)
            covered += low <= p <= high
        self.assertGreaterEqual(covered / trials, 0.93)


class Sprt(unittest.TestCase):
    ARGS = (0.01, 0.04, 0.01, 0.01)

    def test_extremes(self):
        self.assertIsNone(sprt_first_alarm([0] * 100000, *self.ARGS))
        self.assertEqual(sprt_first_alarm([1] * 50, *self.ARGS), 4)      # ceil(ln(99) / ln(4))
        with self.assertRaises(ValueError):
            sprt_first_alarm([0], 0.04, 0.01)

    def test_error_rates_respect_the_design(self):
        rng = random.Random(3)
        day = 2000
        false_alarms = sum(
            sprt_first_alarm((rng.random() < 0.004 for _ in range(day)), *self.ARGS) is not None
            for _ in range(300))
        self.assertLessEqual(false_alarms / 300, 0.03)                   # healthy agent, whole day
        delays = [sprt_first_alarm((rng.random() < 0.07 for _ in range(day)), *self.ARGS) for _ in range(300)]
        self.assertTrue(all(d is not None for d in delays))              # regressed agent always caught
        self.assertLess(sorted(delays)[len(delays) // 2], 200)           # ... typically within 200 calls


class Sampling(unittest.TestCase):
    def test_uniform_deterministic_and_salted(self):
        ids = [f"C{i}" for i in range(100000)]
        picked = [i for i in ids if sampled(i, "s1", 0.05)]
        self.assertAlmostEqual(len(picked) / len(ids), 0.05, delta=0.003)
        self.assertEqual(picked, [i for i in ids if sampled(i, "s1", 0.05)])
        other = {i for i in ids if sampled(i, "s2", 0.05)}
        self.assertLess(len(other & set(picked)) / len(picked), 0.10)    # a new salt reshuffles the sample
        self.assertFalse(any(sampled(i, "s1", 0.0) for i in ids[:1000]))
        self.assertTrue(all(sampled(i, "s1", 1.0) for i in ids[:1000]))

    def test_policy_exposes_every_rule(self):
        self.assertEqual(len(policy().rule_ids), len(set(policy().rule_ids)))
        self.assertIn("FREQUENCY_CAP", policy().rule_ids)


if __name__ == "__main__":
    unittest.main()
