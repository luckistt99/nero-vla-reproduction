"""Offline unittest regressions for tools/diagnose_recap_rollout_gap.py."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from nero_vla_tools import diagnose_recap_rollout_gap as d

DEG = math.pi / 180.0


def vec(j1=0.0, grip_mm=40.0):
    return [j1 * DEG, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, grip_mm / 1000.0]


def make_episode(root, name, rows):
    ep = Path(root) / name
    ep.mkdir(parents=True, exist_ok=True)
    (ep / "timeline.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    (ep / "metadata.json").write_text(json.dumps({"format": 1}), encoding="utf-8")
    return ep


def timeline(
    n=60,
    *,
    measured=None,
    raw=None,
    pos=None,
    chunk=None,
    grip=None,
    mode="policy",
    t0=1_000_000_000,
    dt=33_000_000,
):
    rows = []
    for i in range(n):
        t = t0 + i * dt
        m = measured(i) if measured else vec(0.1 * i)
        r = raw(i) if raw else vec(0.1 * i)
        p = pos(i) if pos else vec(0.1 * i)
        g = grip(i) if grip else 40.0
        m = m[:7] + [g / 1000.0]
        r = r[:7] + [g / 1000.0]
        p = p[:7] + [g / 1000.0]
        ch = chunk(i) if chunk else {"chunk_id": f"1:{i // 20 + 1}"}
        rows.append(
            {"stream": "observation", "mode": mode, "mono_ns": t, "index": i, "measured": m}
        )
        rows.append(
            {
                "stream": "command",
                "mode": mode,
                "mono_ns": t + 1,
                "index": i,
                "position": p,
                "raw_goal": r,
                "policy_chunk": ch,
            }
        )
    rows.append({"stream": "event", "mode": mode, "mono_ns": t + 2, "kind": "end"})
    return rows


class DiagnosisTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def one(self, name="run", rows=None):
        root = self.root / name
        make_episode(root, "episode_0000", rows or timeline())
        return root

    def test_smooth_trajectory_metrics(self):
        r = d._run_report("base", self.one(), 18, 35, 1.0, 0.5, 0.2)
        s = r["summary"]
        self.assertEqual(s["obs_count"], 60)
        self.assertEqual(s["cmd_count"], 60)
        self.assertAlmostEqual(s["policy_ratio"], 1.0)
        self.assertLess(s["raw_goal_max"]["jitter_rate"], 1e-9)
        self.assertLess(s["stall_ratio"], 1e-9)
        # Commands are one tick behind observations in this fixture; the
        # nearest-not-later command is therefore one 0.1 deg step behind.
        self.assertAlmostEqual(s["tracking"]["median_deg"][0], 0.1, places=4)
        self.assertEqual(s["gripper"]["measured_min_mm"], 40.0)

    def test_high_frequency_jitter_detected(self):
        rows = timeline(
            raw=lambda i: vec(0.5 if i % 2 else -0.5), pos=lambda i: vec(0.5 if i % 2 else -0.5)
        )
        s = d._run_report("jit", self.one(rows=rows), 18, 35, 1, 0.5, 0.2)["summary"]
        self.assertGreater(s["raw_goal_max"]["jitter_rate"], 0.8)
        self.assertGreater(s["position_max"]["jitter_rate"], 0.8)
        self.assertGreater(s["raw_goal_max"]["step_max_deg"], 0.2)

    def test_chunk_boundary_jump(self):
        def raw(i):
            return vec(5.0 if i in (20, 40) else 0.0)

        rows = timeline(raw=raw, chunk=lambda i: {"chunk_id": f"1:{i // 20 + 1}"})
        s = d._run_report("chunk", self.one(rows=rows), 18, 35, 1, 0.5, 0.2)["summary"]
        cb = s["chunk_boundary"]
        self.assertEqual(cb["detection"], "policy_chunk")
        self.assertEqual(cb["count"], 2)
        self.assertAlmostEqual(cb["jump_deg"]["max"], 5.0, places=6)

    def test_chunk_fallback_metadata(self):
        root = self.root / "fallback"
        ep = make_episode(
            root,
            "episode_0000",
            timeline(chunk=lambda i: None, raw=lambda i: vec(4.0 if i in (20, 40) else 0.0)),
        )
        (ep / "metadata.json").write_text(json.dumps({"n_action_steps": 20}), encoding="utf-8")
        s = d._run_report("fallback", root, 18, 35, 1, 0.5, 0.2)["summary"]
        cb = s["chunk_boundary"]
        self.assertEqual(cb["detection"], "metadata_chunk_steps")
        self.assertEqual(cb["chunk_steps"], 20)
        self.assertEqual(cb["count"], 2)

    def test_stall_static_measured(self):
        rows = timeline(
            n=91,
            dt=33_000_000,
            measured=lambda i: vec(0.0),
            raw=lambda i: vec(0.0),
            pos=lambda i: vec(0.0),
        )
        s = d._run_report("stall", self.one(rows=rows), 18, 35, 1.0, 0.5, 0.2)["summary"]
        self.assertGreater(s["stall_ratio"], 0.5)
        self.assertGreater(s["stall_duration_s"], 1.0)

    def test_gripper_cycle_and_final_not_released(self):
        def grip(i):
            return 40.0 if (i // 10) % 2 == 0 else 10.0

        rows = timeline(n=60, grip=grip)
        s = d._run_report("grip", self.one(rows=rows), 18, 35, 1, 0.5, 0.2)["summary"]
        g = s["gripper"]
        self.assertEqual(g["measured_min_mm"], 10.0)
        self.assertEqual(g["measured_max_mm"], 40.0)
        self.assertGreaterEqual(g["transitions"], 2)
        self.assertIsNotNone(g["first_close_fraction"])
        self.assertLess(g["final_2s_min_grip_mm"], 20.0)
        self.assertTrue(g["final_2s_not_released"])

    def test_tracking_lag_and_grip_diff(self):
        rows = timeline(
            measured=lambda i: vec(0.1 * i + 0.5, grip_mm=38.0),
            raw=lambda i: vec(0.1 * i, grip_mm=40.0),
            pos=lambda i: vec(0.1 * i, grip_mm=40.0),
        )
        for r in rows:
            if r["stream"] == "observation" and r["mode"] == "policy":
                r["measured"][7] = 0.038
                r["last_command"] = vec(0.1 * r["index"], grip_mm=40.0)
        s = d._run_report("track", self.one(rows=rows), 18, 35, 1, 0.5, 0.2)["summary"]
        self.assertAlmostEqual(s["tracking"]["median_deg"][0], 0.5, places=4)
        self.assertAlmostEqual(s["tracking"]["grip_diff_mm"]["median"], 2.0, places=4)

    def test_human_ratio_and_policy_only_counts(self):
        rows = timeline(n=40)
        human = timeline(n=20, mode="human", t0=1_000_000_000 + 40 * 33_000_000)
        rows = rows + human
        s = d._run_report("human", self.one(rows=rows), 18, 35, 1, 0.5, 0.2)["summary"]
        self.assertGreater(s["human_ratio"], 0.1)
        self.assertLess(s["policy_ratio"], 0.9)
        self.assertEqual(s["obs_count"], 40)
        self.assertEqual(s["cmd_count"], 40)

    def test_observation_last_command_is_used(self):
        rows = timeline()
        for r in rows:
            if r["stream"] == "observation" and r["mode"] == "policy":
                r["last_command"] = vec(0.0)
        s = d._run_report("lastcmd", self.one(rows=rows), 18, 35, 1, 0.5, 0.2)["summary"]
        self.assertEqual(s["tracking"]["aligned_last_command"], 60)
        self.assertEqual(s["tracking"]["aligned_nearest"], 0)

    def test_nan_and_malformed_json_rejected(self):
        rows = timeline()
        rows[0]["measured"][0] = float("nan")
        root = self.root / "bad"
        make_episode(root, "episode_0000", rows)
        self.assertEqual(
            d.main(["--run", f"bad={root}", "--output-json", str(self.root / "bad.json")]), 2
        )
        bad = self.root / "badjson"
        ep = make_episode(bad, "episode_0000", timeline())
        (ep / "timeline.jsonl").write_text("{bad json\n", encoding="utf-8")
        self.assertEqual(
            d.main(["--run", f"badjson={bad}", "--output-json", str(self.root / "bad2.json")]), 2
        )

    def test_multi_run_cli_delta_and_markdown(self):
        base = self.one("base")
        jit = self.root / "jit"
        make_episode(
            jit,
            "episode_0000",
            timeline(
                raw=lambda i: vec(0.5 if i % 2 else -0.5), pos=lambda i: vec(0.5 if i % 2 else -0.5)
            ),
        )
        out_json = self.root / "report.json"
        out_md = self.root / "report.md"
        rc = d.main(
            [
                "--run",
                f"base={base}",
                "--run",
                f"jit={jit}",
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
        self.assertEqual(len(report["runs"]), 2)
        self.assertEqual(report["comparisons"][0]["baseline"], "base")
        self.assertIn("raw_jitter", report["comparisons"][0]["delta"])
        md = out_md.read_text(encoding="utf-8")
        self.assertIn("Delta vs first baseline", md)
        self.assertIn("diagnostic_only=true", md)

    def test_discovery_nested_and_episode_count(self):
        root = self.root / "nested"
        make_episode(root / "session_a", "episode_0000", timeline(n=10))
        make_episode(root / "session_b", "episode_0001", timeline(n=10))
        runs = d._run_report("nested", root, 18, 35, 1, 0.5, 0.2)
        self.assertEqual(runs["episode_count"], 2)
        self.assertEqual(len(runs["episodes"]), 2)

    def test_single_episode_path_supported(self):
        root = self.root / "single"
        ep = make_episode(root, "episode_0000", timeline(n=10))
        self.assertEqual(len(d.discover_episodes(ep)), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
