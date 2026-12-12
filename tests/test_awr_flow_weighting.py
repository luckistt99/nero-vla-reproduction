"""Offline tests for tools/awr_flow_weighting.py."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np


from nero_vla_tools import awr_flow_weighting as awr


def actions_with_grip(grips_mm):
    out = np.zeros((len(grips_mm), 8), dtype=np.float64)
    out[:, 7] = np.asarray(grips_mm, dtype=np.float64) / 1000.0
    return out


class TailMaskTests(unittest.TestCase):
    def test_failed_long_tail_marked_only_in_episode(self):
        actions = actions_with_grip([30, 1, 1, 1, 30, 1, 1, 1, 1, 1])
        ids = ["e0"] * 4 + ["e1"] * 6
        mask = awr.detect_empty_grasp_tail_mask(actions, ids, min_run_frames=3, is_success=False)
        np.testing.assert_array_equal(
            mask, [False, True, True, True, False, True, True, True, True, True]
        )

    def test_short_runs_do_not_cross_episode_boundary(self):
        actions = actions_with_grip([1] * 10 + [1] * 10)
        ids = ["e0"] * 10 + ["e1"] * 10
        mask = awr.detect_empty_grasp_tail_mask(actions, ids, min_run_frames=15, is_success=False)
        self.assertFalse(mask.any())

    def test_success_true_is_preserved_unless_filter_all(self):
        actions = actions_with_grip([1] * 20)
        ids = ["e0"] * 20
        self.assertFalse(
            awr.detect_empty_grasp_tail_mask(actions, ids, min_run_frames=15, is_success=True).any()
        )
        self.assertTrue(
            awr.detect_empty_grasp_tail_mask(
                actions, ids, min_run_frames=15, is_success=True, filter_all_long_closed=True
            ).all()
        )

    def test_tail_validation(self):
        with self.assertRaises(awr.AWRWeightError):
            awr.detect_empty_grasp_tail_mask(np.zeros((3, 7)), [0, 1, 2])
        with self.assertRaises(awr.AWRWeightError):
            awr.detect_empty_grasp_tail_mask(np.zeros((3, 8)), [0, 1])
        bad = np.zeros((3, 8))
        bad[0, 0] = np.nan
        with self.assertRaises(awr.AWRWeightError):
            awr.detect_empty_grasp_tail_mask(bad, [0, 1, 2])
        with self.assertRaises(awr.AWRWeightError):
            awr.detect_empty_grasp_tail_mask(np.zeros((3, 8)), [0, 1, 2], close_thresh_mm=-1)
        with self.assertRaises(awr.AWRWeightError):
            awr.detect_empty_grasp_tail_mask(np.zeros((3, 8)), [0, 1, 2], min_run_frames=0)


class WeightTests(unittest.TestCase):
    def test_exp_75_25_normalization_and_mean_one(self):
        adv = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
        src = ["sft"] * 4 + ["auto_success"] * 4
        w, s = awr.compute_awr_weights(adv, src, mode="exp", beta=0.5)
        self.assertAlmostEqual(s["effective_sft_share"], 0.75, places=12)
        self.assertAlmostEqual(s["effective_rollout_share"], 0.25, places=12)
        self.assertAlmostEqual(float(w.mean()), 1.0, places=12)
        self.assertAlmostEqual(float(w[:4].sum()), 6.0, places=12)
        self.assertAlmostEqual(float(w[4:].sum()), 2.0, places=12)
        self.assertEqual(s["nonzero_rollout_frac"], 1.0)
        self.assertFalse(s["hardware_verified"])

    def test_beta_monotonic_and_max_clip(self):
        adv = np.array([0.0, 0.0, 0.1, 0.2])
        src = ["sft", "sft", "auto_success", "auto_success"]
        w_lo, _ = awr.compute_awr_weights(adv, src, beta=0.5)
        w_hi, _ = awr.compute_awr_weights(adv, src, beta=2.0)
        self.assertGreater(w_lo[3] / w_lo[2], w_hi[3] / w_hi[2])
        w_clip, _ = awr.compute_awr_weights(
            np.array([0.0, 100.0]), ["sft", "auto_success"], beta=0.5, w_max=0.5
        )
        self.assertLessEqual(float(w_clip[1]), 0.5 + 1e-12)

    def test_filtered_positive_and_drop_mask(self):
        adv = np.array([0.1, -1.0, 2.0])
        src = ["sft", "auto_success", "auto_success"]
        w, s = awr.compute_awr_weights(adv, src, mode="filtered_positive")
        self.assertEqual(w[1], 0.0)
        self.assertGreater(w[2], 0.0)
        self.assertEqual(s["nonzero_rollout_count"], 1)
        w2, s2 = awr.compute_awr_weights(
            np.array([0.1, 2.0, 3.0]),
            ["sft", "auto_success", "auto_success"],
            drop_mask=[False, False, True],
        )
        self.assertEqual(w2[2], 0.0)
        self.assertEqual(s2["dropped_count"], 1)

    def test_weight_validation(self):
        with self.assertRaises(awr.AWRWeightError):
            awr.compute_awr_weights([1.0, np.nan], ["sft", "auto"])
        with self.assertRaises(awr.AWRWeightError):
            awr.compute_awr_weights([1.0], ["sft", "auto"])
        with self.assertRaises(awr.AWRWeightError):
            awr.compute_awr_weights([1.0, 1.0], ["sft", "auto"], beta=0)
        with self.assertRaises(awr.AWRWeightError):
            awr.compute_awr_weights([1.0, 1.0], ["sft", "auto"], sft_target_share=1.0)
        with self.assertRaises(awr.AWRWeightError):
            awr.compute_awr_weights([1.0, -1.0], ["sft", "auto"], mode="filtered_positive")
        with self.assertRaises(awr.AWRWeightError):
            awr.compute_awr_weights([1.0, 1.0], ["sft", "auto"], drop_mask=[True, True])

    def test_action_dim_weights(self):
        d = awr.build_action_dim_weights(1.0, 2.5)
        self.assertEqual(d.shape, (8,))
        self.assertEqual(d.dtype, np.float64)
        np.testing.assert_array_equal(d, [1, 1, 1, 1, 1, 1, 1, 2.5])
        for bad in (0, -1, np.nan, np.inf):
            with self.assertRaises(awr.AWRWeightError):
                awr.build_action_dim_weights(bad, 2.5)


class LossTests(unittest.TestCase):
    def test_weighted_flow_and_anchor_exact(self):
        pred = np.array([[1.0] * 8, [2.0] * 8])
        target = np.zeros((2, 8))
        sw = np.array([1.0, 2.0])
        dw = np.array([1, 1, 1, 1, 1, 1, 1, 2.5], dtype=np.float64)
        out = awr.compute_weighted_flow_and_anchor_loss(
            pred, target, sw, dw, param_delta_sq_sum=3.0, anchor_lambda=0.5
        )
        # first: 7*1 + 2.5*1 = 9.5; second: (7*4 + 2.5*4)*2 = 76; mean = 42.75
        self.assertAlmostEqual(out["arm_loss"], (7.0 + 28.0 * 2.0) / 2.0)
        self.assertAlmostEqual(out["gripper_loss"], (2.5 + 10.0 * 2.0) / 2.0)
        self.assertAlmostEqual(out["flow_loss"], 42.75)
        self.assertAlmostEqual(out["anchor_loss"], 1.5)
        self.assertAlmostEqual(out["total_loss"], 44.25)

    def test_loss_validation(self):
        good = np.zeros((2, 8))
        with self.assertRaises(awr.AWRWeightError):
            awr.compute_weighted_flow_and_anchor_loss(good, good, [1], [1] * 8)
        with self.assertRaises(awr.AWRWeightError):
            awr.compute_weighted_flow_and_anchor_loss(good, good, [1, 1], [1] * 7)
        with self.assertRaises(awr.AWRWeightError):
            awr.compute_weighted_flow_and_anchor_loss(good, good, [1, 1], [1] * 8, anchor_lambda=-1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
