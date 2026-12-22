"""Offline checks for BF16 comparisons and ordered motion scoring."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_qwen3_vl_bf16_long import measure
from score_qwen3_vl_motion import match_events, turns


class TraceTests(unittest.TestCase):
    def setUp(self):
        self.cuda = np.array([[1., 3.], [2., 2.], [3., 2.], [3., 1.]])
        self.hf = np.array([[1., 3.], [1., 2.], [4., 1.], [3., 1.]])
        self.ids = ([1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1])

    def test_free_and_same_prefix_are_distinct(self):
        result = measure(self.cuda, self.hf, *self.ids)
        self.assertEqual(result["first_free_difference"], 2)
        self.assertEqual(result["free_prefix_tokens"], 1)
        self.assertEqual(result["same_prefix_argmax_matches"], 3)
        self.assertEqual(result["same_prefix_disagreements"][0]["cuda_advantage"], 0)
        self.assertIsNone(measure(self.cuda, self.cuda, *([self.ids[0]] * 3))["first_free_difference"])

    def test_inconsistent_decisions(self):
        for index in range(3):
            ids = [row.copy() for row in self.ids]
            ids[index][0] = 0
            with self.assertRaises(ValueError):
                measure(self.cuda, self.hf, *ids)

    def test_corrupt_logits(self):
        for value in [np.inf, np.nan, -np.inf]:
            invalid = self.hf.copy()
            invalid[-1, 1] = value
            with self.assertRaises(ValueError):
                measure(self.cuda, invalid, *self.ids)

    def test_event_matching_respects_sign_and_distance(self):
        true = turns([0, 15, 30, 45], [50, 700, 50, 200], 120)
        self.assertEqual(true, {"initial": 1, "turns": [15, 30]})
        self.assertEqual(match_events(true, true)["matched"], 2)
        self.assertEqual(match_events({"initial": -1, "turns": [15]}, true)["matched"], 0)
        shifted = match_events({"initial": 1, "turns": [6, 40]}, true)
        self.assertEqual((shifted["matched"], shifted["extra"], shifted["missed"]), (1, 1, 1))


if __name__ == "__main__":
    unittest.main()
