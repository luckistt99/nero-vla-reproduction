"""Offline tests for tools/audit_checkpoint_integrity.py."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest

import numpy as np


from nero_vla_tools import audit_checkpoint_integrity as ci


def make_safetensors(path, tensors):
    """tensors: name -> (dtype, shape, raw_bytes)."""
    header = {}
    data = b""
    for name, (dtype, shape, raw) in tensors.items():
        start = len(data)
        data += raw
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [start, len(data)]}
    header["__metadata__"] = {"format": "pt"}
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    Path(path).write_bytes(struct.pack("<Q", len(hb)) + hb + data)
    return path


def make_ckpt(root, tensors=None, *, state_name="norm_stats.json"):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if tensors is None:
        tensors = {
            "model.paligemma_with_expert.paligemma.frozen": (
                "F32",
                [2],
                np.arange(2, dtype=np.float32).tobytes(),
            )
        }
    make_safetensors(root / "model.safetensors", tensors)
    (root / "config.json").write_text("{}", encoding="utf-8")
    (root / "policy_preprocessor.json").write_text(
        json.dumps({"state_file": state_name}), encoding="utf-8"
    )
    (root / "policy_postprocessor.json").write_text(
        json.dumps({"state_file": state_name}), encoding="utf-8"
    )
    (root / "TASK_PROMPT.txt").write_text("prompt", encoding="utf-8")
    (root / "task_identity.json").write_text("{}", encoding="utf-8")
    (root / "tokenizer").mkdir(exist_ok=True)
    (root / "tokenizer" / "tokenizer.model").write_bytes(b"tok")
    (root / state_name).write_bytes(b"norm")
    return root


def eval_report(candidate):
    return {
        "models": {
            "base_120k_sft": {
                "sft_arm_mae_deg": 1.0,
                "sft_grip_mae_mm": 0.10,
                "j2j4_shift_deg": 0.0,
                "grip_bias_mm": 0.0,
            },
            "recap_cfg_v2": candidate,
        }
    }


class HeaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_valid_header_and_metadata_ignored(self):
        p = make_safetensors(
            self.dir / "m.safetensors",
            {
                "w": ("F32", [2, 2], np.arange(4, dtype=np.float32).tobytes()),
                "b": ("F16", [2], np.arange(2, dtype=np.float16).tobytes()),
            },
        )
        h = ci.read_safetensors_header(p)
        self.assertEqual(set(h), {"w", "b"})
        self.assertEqual(h["w"]["dtype"], "F32")
        self.assertEqual(h["w"]["shape"], [2, 2])
        self.assertEqual(h["w"]["data_offsets"], [0, 16])
        self.assertNotIn("__metadata__", h)

    def test_truncated_malformed_and_oversize_rejected(self):
        p = self.dir / "short.safetensors"
        p.write_bytes(b"\x01\x02\x03")
        with self.assertRaises(ci.CheckpointIntegrityError):
            ci.read_safetensors_header(p)
        p.write_bytes(struct.pack("<Q", 100) + b"{}")
        with self.assertRaises(ci.CheckpointIntegrityError):
            ci.read_safetensors_header(p)
        hb = b"{bad json"
        p.write_bytes(struct.pack("<Q", len(hb)) + hb)
        with self.assertRaises(ci.CheckpointIntegrityError):
            ci.read_safetensors_header(p)
        p.write_bytes(struct.pack("<Q", 101 * 1024 * 1024))
        with self.assertRaises(ci.CheckpointIntegrityError):
            ci.read_safetensors_header(p)

    def test_downcast_missing_new_shape(self):
        base = make_safetensors(
            self.dir / "base.safetensors",
            {
                "a": ("F32", [2], np.zeros(2, np.float32).tobytes()),
                "b": ("F32", [1], np.zeros(1, np.float32).tobytes()),
            },
        )
        cand = make_safetensors(
            self.dir / "cand.safetensors",
            {
                "a": ("BF16", [3], np.zeros(3, np.float32).tobytes()[:6]),
                "c": ("F32", [1], np.zeros(1, np.float32).tobytes()),
            },
        )
        r = ci.compare_safetensors_headers(base, cand)
        self.assertFalse(r["ok"])
        self.assertEqual(r["downcast_count"], 1)
        self.assertIn("a", r["downcast_keys"])
        self.assertIn("b", r["missing_keys"])
        self.assertIn("c", r["new_keys"])
        self.assertIn("a", r["shape_mismatches"])

    def test_frozen_bytes_changed_and_ok(self):
        base = make_safetensors(
            self.dir / "b.safetensors",
            {
                "model.paligemma_with_expert.paligemma.vision.w": (
                    "F32",
                    [2],
                    np.array([1, 2], np.float32).tobytes(),
                ),
                "expert.w": ("F32", [2], np.array([3, 4], np.float32).tobytes()),
            },
        )
        same = make_safetensors(
            self.dir / "c.safetensors",
            {
                "model.paligemma_with_expert.paligemma.vision.w": (
                    "F32",
                    [2],
                    np.array([1, 2], np.float32).tobytes(),
                ),
                "expert.w": ("F32", [2], np.array([3, 4], np.float32).tobytes()),
            },
        )
        self.assertTrue(ci.check_frozen_exact_bytes(base, same)["ok"])
        changed = make_safetensors(
            self.dir / "d.safetensors",
            {
                "model.paligemma_with_expert.paligemma.vision.w": (
                    "F32",
                    [2],
                    np.array([1, 9], np.float32).tobytes(),
                ),
                "expert.w": ("F32", [2], np.array([3, 4], np.float32).tobytes()),
            },
        )
        r = ci.check_frozen_exact_bytes(base, changed)
        self.assertFalse(r["ok"])
        self.assertIn("model.paligemma_with_expert.paligemma.vision.w", r["changed_keys"])


class SidecarTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_complete_and_missing_empty(self):
        ck = make_ckpt(self.dir / "ck")
        r = ci.check_checkpoint_sidecars(ck)
        self.assertTrue(r["ok"], r)
        shutil.rmtree(ck / "tokenizer")
        r = ci.check_checkpoint_sidecars(ck)
        self.assertFalse(r["ok"])
        self.assertIn("tokenizer/", r["missing"])
        ck2 = make_ckpt(self.dir / "ck2")
        (ck2 / "norm_stats.json").unlink()
        r = ci.check_checkpoint_sidecars(ck2)
        self.assertIn("policy_preprocessor.json:state_file=norm_stats.json", r["missing"])
        ck3 = make_ckpt(self.dir / "ck3")
        (ck3 / "norm_stats.json").write_bytes(b"")
        r = ci.check_checkpoint_sidecars(ck3)
        self.assertTrue(r["empty"])
        ck4 = make_ckpt(self.dir / "ck4")
        (ck4 / "policy_preprocessor.json").unlink()
        self.assertIn("policy_preprocessor.json", ci.check_checkpoint_sidecars(ck4)["missing"])


class GateTests(unittest.TestCase):
    def test_pass_and_forced_flags(self):
        r = ci.evaluate_offline_gate(
            eval_report(
                {
                    "sft_arm_mae_deg": 1.02,
                    "sft_grip_mae_mm": 0.12,
                    "j2j4_shift_deg": 0.5,
                    "grip_bias_mm": 0.1,
                }
            )
        )
        self.assertTrue(r["pass"])
        self.assertTrue(r["diagnostic_only"])
        self.assertFalse(r["hardware_verified"])
        self.assertIn("recap_cfg_v2", r["models"])
        self.assertEqual(r["models"]["recap_cfg_v2"]["failed_rules"], [])

    def test_multiple_failures(self):
        r = ci.evaluate_offline_gate(
            eval_report(
                {
                    "sft_arm_mae_deg": 1.10,
                    "sft_grip_mae_mm": 0.30,
                    "j2j4_shift_deg": 2.0,
                    "grip_bias_mm": -0.6,
                }
            )
        )
        self.assertFalse(r["pass"])
        f = r["models"]["recap_cfg_v2"]["failed_rules"]
        for code in (
            "sft_arm_regression_deg",
            "sft_grip_regression_mm",
            "joint_shift_deg",
            "abs_grip_bias_mm",
        ):
            self.assertIn(code, f)

    def test_missing_baseline_and_nan(self):
        with self.assertRaises(ci.CheckpointIntegrityError):
            ci.evaluate_offline_gate({"models": {"x": {}}})
        with self.assertRaises(ci.CheckpointIntegrityError):
            ci.evaluate_offline_gate(
                eval_report(
                    {
                        "sft_arm_mae_deg": np.nan,
                        "sft_grip_mae_mm": 0.1,
                        "j2j4_shift_deg": 0.0,
                        "grip_bias_mm": 0.0,
                    }
                )
            )


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.base = make_ckpt(self.dir / "base")

    def tearDown(self):
        self.tmp.cleanup()

    def _eval(self, candidate):
        p = self.dir / "eval.json"
        p.write_text(json.dumps(eval_report(candidate)), encoding="utf-8")
        return p

    def test_cli_ok_json_markdown(self):
        cand = make_ckpt(self.dir / "cand")
        eval_p = self._eval(
            {
                "sft_arm_mae_deg": 1.02,
                "sft_grip_mae_mm": 0.12,
                "j2j4_shift_deg": 0.2,
                "grip_bias_mm": 0.1,
            }
        )
        out_json = self.dir / "out.json"
        out_md = self.dir / "out.md"
        rc = ci.main(
            [
                "--base-ckpt",
                str(self.base),
                "--cand-ckpt",
                str(cand),
                "--eval-json",
                str(eval_p),
                "--strict-gate",
                "--output-json",
                str(out_json),
                "--output-md",
                str(out_md),
            ]
        )
        self.assertEqual(rc, 0)
        report = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertTrue(report["diagnostic_only"])
        self.assertFalse(report["hardware_verified"])
        self.assertTrue(report["integrity_ok"])
        self.assertTrue(report["gate_ok"])
        self.assertIn("hardware_verified=false", out_md.read_text(encoding="utf-8"))

    def test_cli_integrity_downcast_returns_2(self):
        cand = make_ckpt(
            self.dir / "cand_bad",
            {
                "model.paligemma_with_expert.paligemma.frozen": (
                    "BF16",
                    [2],
                    np.zeros(2, np.float16).tobytes(),
                )
            },
        )
        rc = ci.main(
            [
                "--base-ckpt",
                str(self.base),
                "--cand-ckpt",
                str(cand),
                "--output-json",
                str(self.dir / "bad.json"),
            ]
        )
        self.assertEqual(rc, 2)
        report = json.loads((self.dir / "bad.json").read_text(encoding="utf-8"))
        self.assertFalse(report["integrity_ok"])

    def test_cli_strict_gate_returns_2(self):
        cand = make_ckpt(self.dir / "cand_gate")
        eval_p = self._eval(
            {
                "sft_arm_mae_deg": 1.20,
                "sft_grip_mae_mm": 0.10,
                "j2j4_shift_deg": 0.0,
                "grip_bias_mm": 0.0,
            }
        )
        self.assertEqual(
            ci.main(
                [
                    "--base-ckpt",
                    str(self.base),
                    "--cand-ckpt",
                    str(cand),
                    "--eval-json",
                    str(eval_p),
                    "--strict-gate",
                ]
            ),
            2,
        )
        self.assertEqual(
            ci.main(
                [
                    "--base-ckpt",
                    str(self.base),
                    "--cand-ckpt",
                    str(cand),
                    "--eval-json",
                    str(eval_p),
                ]
            ),
            0,
        )

    def test_cli_frozen_bytes_returns_2(self):
        cand = make_ckpt(
            self.dir / "cand_frozen",
            {
                "model.paligemma_with_expert.paligemma.frozen": (
                    "F32",
                    [2],
                    np.array([1, 99], np.float32).tobytes(),
                )
            },
        )
        self.assertEqual(
            ci.main(
                ["--base-ckpt", str(self.base), "--cand-ckpt", str(cand), "--check-frozen-bytes"]
            ),
            2,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
