import unittest

import numpy as np

from baseline.mstcn.newstrength import phase_annotations


class NewStrengthAnnotationsTest(unittest.TestCase):
    def test_complete_cycle_and_one_phase_are_handled_per_wrist(self):
        t = 40 * np.arange(10, dtype=np.int64)
        present = np.ones(len(t), bool)
        left = np.array(["rest", "curl_phase1", "curl_phase1", "curl_transition", "curl_phase2",
                         "rest", "hold_phase1", "hold_phase1", "rest", "rest"])
        right = np.array(["rest", "curl_phase1", "curl_phase1", "curl_transition", "curl_transition",
                          "rest", "hold_phase1", "hold_phase1", "rest", "rest"])

        _, valid, boundary, coverage, reps, _, clips = phase_annotations(t, left, np.arange(len(t)), present)
        self.assertEqual([(r["start_ms"], r["end_ms"]) for r in reps], [(40, 200)])
        self.assertEqual([clip["station"] for clip in clips], ["curl"])
        self.assertEqual(boundary.sum(axis=0).tolist(), [1, 1])
        self.assertFalse(valid[6:8].any())
        self.assertFalse(coverage[6:8].any())

        _, valid, _, coverage, reps, _, clips = phase_annotations(t, right, np.arange(len(t)), present)
        self.assertEqual((reps, clips), ([], []))
        self.assertFalse(valid[1:5].any())
        self.assertFalse(coverage[6:8].any())
