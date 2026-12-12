"""Offline tests for tools/audit_recap_cfg_dataset.py."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np


from nero_vla_tools import audit_recap_cfg_dataset as a


def rec(grip_mm, source, positive, episode="e0", idx=0, numeric=False):
    row = {
        "action": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, grip_mm / 1000.0],
        "state": [0.0] * 8,
        "source": source,
        "episode": episode,
        "frame_index": idx,
    }
    if numeric:
        row["advantage"] = 1.0 if positive else -1.0
    else:
        row["advantage_positive"] = bool(positive)
    return row


class SamplingTests(unittest.TestCase):
    def test_unbalanced_vs_balanced_detects_weight_bias(self):
        r = a.audit_sampling_mix(["a", "b"], [100, 900], False)
        self.assertTrue(r["weight_bias_over_5pct"])
        self.assertEqual(len(r["warnings"]), 2)
        self.assertAlmostEqual(r["effective_shares"][0], 0.1)
        self.assertAlmostEqual(r["effective_shares"][1], 0.9)
        self.assertAlmostEqual(r["declared_weight_shares"][0], 0.5)
        b = a.audit_sampling_mix(["a", "b"], [100, 900], True)
        self.assertFalse(b["weight_bias_over_5pct"])
        self.assertAlmostEqual(b["effective_shares"][0], 0.5)
        self.assertAlmostEqual(b["unbalanced_shares"][0], 0.1)
        self.assertAlmostEqual(b["entries"][0]["balance_mode_difference_pp"], -40.0)

    def test_explicit_weights_and_frame_counts(self):
        entries = [{"path": "a", "weight": 3.0}, {"path": "b", "weight": 1.0}]
        r = a.audit_sampling_mix(entries, [100, 900], False)
        self.assertAlmostEqual(r["effective_shares"][0], 300.0 / 1200.0)
        b = a.audit_sampling_mix(entries, [100, 900], True)
        self.assertAlmostEqual(b["effective_shares"][0], 0.75)
        self.assertAlmostEqual(b["unbalanced_shares"][0], 0.25)

    def test_sampling_validation(self):
        with self.assertRaises(a.AuditError):
            a.audit_sampling_mix(["a"], [1, 2], False)
        with self.assertRaises(a.AuditError):
            a.audit_sampling_mix(["a"], [0], False)
        with self.assertRaises(a.AuditError):
            a.audit_sampling_mix([{"path": "a", "weight": -1}], [10], False)
        with self.assertRaises(a.AuditError):
            a.audit_sampling_mix([{"path": "a", "weight": np.nan}], [10], False)
        with self.assertRaises(a.AuditError):
            a.audit_sampling_mix(["a"], [10], "yes")


class AdvantageTests(unittest.TestCase):
    def test_source_and_sign_layering(self):
        records = [
            rec(0, "sft", True, "e0", 0),
            rec(5, "sft", True, "e0", 1),
            rec(30, "sft", False, "e1", 0),
            rec(10, "auto_success", True, "e2", 0),
        ]
        r = a.audit_advantage_records(records)
        self.assertEqual(r["record_count"], 4)
        self.assertEqual(r["positive_count"], 3)
        self.assertAlmostEqual(r["positive_ratio"], 0.75)
        self.assertEqual(r["by_source"]["sft"]["count"], 3)
        self.assertEqual(r["by_source"]["sft"]["positive"]["count"], 2)
        self.assertEqual(r["by_source"]["sft"]["negative"]["count"], 1)
        self.assertAlmostEqual(r["by_source"]["sft"]["positive"]["empty_grasp_close_ratio"], 0.5)

    def test_grip_ranges_and_quantiles(self):
        records = [rec(0, "sft", True, "e0", i) for i in range(4)]
        records += [
            rec(2, "sft", True, "e0", 4),
            rec(20, "sft", True, "e0", 5),
            rec(21, "sft", True, "e0", 6),
        ]
        r = a.audit_advantage_records(records)
        g = r["by_source"]["sft"]["positive"]
        self.assertAlmostEqual(g["empty_grasp_close_ratio"], 4 / 7)
        self.assertAlmostEqual(g["holding_ratio_2_20_mm"], 2 / 7)
        self.assertAlmostEqual(g["open_ratio_gt_20_mm"], 1 / 7)
        self.assertGreaterEqual(g["grip_action_mm"]["p90"], g["grip_action_mm"]["p10"])

    def test_jitter_never_crosses_episode_boundary(self):
        records = [
            rec(0, "sft", True, "e0", 0),
            rec(1, "sft", True, "e0", 1),
            rec(100, "sft", True, "e1", 0),
            rec(101, "sft", True, "e1", 1),
        ]
        r = a.audit_advantage_records(records)
        self.assertAlmostEqual(r["by_source"]["sft"]["positive"]["grip_step_jitter_p95_mm"], 1.0)
        self.assertLess(r["by_source"]["sft"]["positive"]["grip_step_jitter_p95_mm"], 2.0)

    def test_missing_episode_does_not_cross_diff(self):
        records = [rec(0, "sft", True, None, 0), rec(50, "sft", True, None, 1)]
        for r in records:
            r.pop("episode")
        r = a.audit_advantage_records(records)
        self.assertEqual(r["missing_episode_count"], 2)
        self.assertIsNone(r["by_source"]["sft"]["positive"]["grip_step_jitter_p95_mm"])

    def test_numeric_advantage_and_invalid_records(self):
        records = [rec(10, "sft", True, numeric=True), rec(20, "sft", False, numeric=True)]
        r = a.audit_advantage_records(records)
        self.assertEqual(r["positive_ratio"], 0.5)
        bad = [rec(10, "sft", True)]
        bad[0]["action"] = [0] * 7
        with self.assertRaises(a.AuditError):
            a.audit_advantage_records(bad)
        bad = [rec(10, "sft", True)]
        bad[0]["state"][0] = np.nan
        with self.assertRaises(a.AuditError):
            a.audit_advantage_records(bad)
        bad = [rec(10, "sft", True)]
        bad[0].pop("source")
        with self.assertRaises(a.AuditError):
            a.audit_advantage_records(bad)
        bad = [rec(10, "sft", True)]
        bad[0]["advantage_positive"] = 1
        with self.assertRaises(a.AuditError):
            a.audit_advantage_records(bad)


class ConfigTests(unittest.TestCase):
    def _reports(self):
        adv = {
            "positive_ratio": 0.8,
            "by_source": {
                "sft": {
                    "all": {"empty_grasp_close_ratio": 0.0},
                    "positive": {"count": 4, "empty_grasp_close_ratio": 0.0},
                },
                "auto_success": {"positive": {"count": 4, "empty_grasp_close_ratio": 0.5}},
                "human": {"positive": {"count": 2, "empty_grasp_close_ratio": 0.6}},
            },
        }
        mix = {"weight_bias_over_5pct": True, "warnings": [{"path": "a"}]}
        return adv, mix

    def test_all_risk_findings(self):
        adv, mix = self._reports()
        config = {
            "cfg": {
                "positive_only_conditional": True,
                "cfgrl_guidance_scale": 1.0,
                "train_expert_only": True,
                "learning_rate": 1e-5,
            }
        }
        r = a.audit_cfg_config(config, mix, adv)
        codes = {f["code"] for f in r["findings"]}
        self.assertIn("POSITIVE_ONLY_AND_HIGH_POSITIVE_RATIO", codes)
        self.assertIn("CFG_GUIDANCE_NOT_EXTRAPOLATING", codes)
        self.assertIn("FROZEN_VLM_LOW_LR_POS_NEG_SEPARATION", codes)
        self.assertIn("GRIPPER_EMPTY_CLOSE_CONTAMINATION", codes)
        self.assertIn("SAMPLING_WEIGHT_BIAS", codes)
        self.assertGreaterEqual(r["summary"]["high_count"], 2)
        self.assertFalse(r["hardware_verified"])

    def test_no_findings_when_safe(self):
        adv = {
            "positive_ratio": 0.5,
            "by_source": {
                "sft": {"all": {"empty_grasp_close_ratio": 0.1}},
                "auto_success": {"positive": {"count": 2, "empty_grasp_close_ratio": 0.1}},
            },
        }
        config = {
            "positive_only_conditional": False,
            "cfgrl_guidance_scale": 1.5,
            "train_expert_only": False,
            "learning_rate": 1e-3,
        }
        r = a.audit_cfg_config(config, {"weight_bias_over_5pct": False}, adv)
        self.assertEqual(r["findings"], [])

    def test_config_validation(self):
        adv = {"positive_ratio": 0.5, "by_source": {}}
        with self.assertRaises(a.AuditError):
            a.audit_cfg_config({"positive_only_conditional": "yes"}, {}, adv)
        with self.assertRaises(a.AuditError):
            a.audit_cfg_config({"cfgrl_guidance_scale": np.nan}, {}, adv)
        with self.assertRaises(a.AuditError):
            a.audit_cfg_config({}, {}, {"by_source": {}})


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _records(self, source, close_grip):
        out = []
        for i in range(4):
            out.append(rec(close_grip if i % 2 else 30.0, source, True, "e0", i))
        return out

    def test_cli_end_to_end_json_markdown(self):
        sft = self.dir / "sft"
        auto = self.dir / "auto"
        sft.mkdir()
        auto.mkdir()
        (sft / "records.json").write_text(json.dumps(self._records("sft", 30.0)), encoding="utf-8")
        (auto / "records.json").write_text(
            json.dumps(self._records("auto_success", 0.0)), encoding="utf-8"
        )
        cfg = {
            "train_data_paths": ["sft", "auto"],
            "frame_counts": [4, 4],
            "dataset_weights": [1.0, 1.0],
            "balance_dataset_weights": False,
            "cfg": {
                "positive_only_conditional": True,
                "cfgrl_guidance_scale": 1.0,
                "train_expert_only": True,
                "learning_rate": 1e-5,
            },
        }
        cp = self.dir / "NERO_TRAINING.json"
        cp.write_text(json.dumps(cfg), encoding="utf-8")
        out_json = self.dir / "audit.json"
        out_md = self.dir / "audit.md"
        rc = a.main(
            [
                "--training-config",
                str(cp),
                "--output-json",
                str(out_json),
                "--output-md",
                str(out_md),
            ]
        )
        self.assertEqual(rc, 0)
        obj = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertTrue(obj["diagnostic_only"])
        self.assertFalse(obj["hardware_verified"])
        self.assertEqual(obj["record_count"], 8)
        codes = {f["code"] for f in obj["cfg"]["findings"]}
        self.assertIn("GRIPPER_EMPTY_CLOSE_CONTAMINATION", codes)
        md = out_md.read_text(encoding="utf-8")
        self.assertIn("diagnostic_only=true", md)
        self.assertIn("Findings", md)

    def test_npz_loader(self):
        p = self.dir / "data.npz"
        n = 3
        np.savez(
            p,
            action=np.zeros((n, 8), np.float32),
            state=np.zeros((n, 8), np.float32),
            source=np.array(["sft"] * n),
            episode=np.array(["e0"] * n),
            advantage_positive=np.array([True] * n),
        )
        recs = a.load_records_from_path(p)
        self.assertEqual(len(recs), 3)
        r = a.audit_advantage_records(recs)
        self.assertEqual(r["positive_count"], 3)

    def test_directory_aux_advantage_merge(self):
        d = self.dir / "aux"
        d.mkdir()
        rows = self._records("sft", 30.0)
        for r in rows:
            r.pop("advantage_positive")
        (d / "records.json").write_text(json.dumps(rows), encoding="utf-8")
        np.save(d / "advantages.npy", np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64))
        recs = a.load_records_from_path(d)
        self.assertEqual(len(recs), 4)
        r = a.audit_advantage_records(recs)
        self.assertEqual(r["positive_count"], 2)

    def test_nan_cli_rejected(self):
        d = self.dir / "bad"
        d.mkdir()
        bad = [rec(10, "sft", True)]
        bad[0]["action"][0] = float("nan")
        (d / "records.json").write_text(json.dumps(bad), encoding="utf-8")
        rc = a.main(["--data-dir", str(d), "--output-json", str(self.dir / "bad.json")])
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
