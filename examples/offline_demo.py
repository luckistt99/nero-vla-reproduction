"""Generate synthetic CPU-only examples; these are not robot experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from nero_vla_tools import audit_recap_cfg_dataset as dataset
from nero_vla_tools import awr_flow_weighting as awr
from nero_vla_tools import diagnose_recap_rollout_gap as diagnosis
from nero_vla_tools.geometry import ply_backend_compat as ply


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def make_synthetic_run(root, *, jitter=False):
    episode = root / "episode_0000"
    episode.mkdir(parents=True, exist_ok=True)
    rows = []
    n = 90
    for i in range(n):
        t = 1_000_000_000 + i * 33_000_000
        measured = [0.001 * i] + [0.0] * 6 + [0.04]
        command = measured.copy()
        if jitter:
            command[0] += 0.01 if i % 2 else -0.01
            command[7] = 0.0005 if i >= 40 else 0.04
        rows.append(
            {
                "stream": "observation",
                "mode": "policy",
                "mono_ns": t,
                "index": i,
                "measured": measured,
            }
        )
        rows.append(
            {
                "stream": "command",
                "mode": "policy",
                "mono_ns": t + 1,
                "index": i,
                "position": command,
                "raw_goal": command,
                "policy_chunk": {"chunk_id": f"demo:{i // 30}"},
            }
        )
    rows.append({"stream": "event", "mode": "policy", "mono_ns": t + 2, "kind": "end"})
    (episode / "timeline.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    save_json(episode / "metadata.json", {"synthetic": True, "n_action_steps": 30})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("demo_output"))
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    for label, jitter in (("smooth", False), ("jitter", True)):
        make_synthetic_run(out / label, jitter=jitter)
    rc = diagnosis.main(
        [
            "--run",
            f"smooth={out / 'smooth'}",
            "--run",
            f"jitter={out / 'jitter'}",
            "--output-json",
            str(out / "rollout_diagnostics.json"),
            "--output-md",
            str(out / "rollout_diagnostics.md"),
        ]
    )
    if rc:
        raise RuntimeError(f"diagnosis failed with code {rc}")
    mix = {
        "synthetic": True,
        "diagnostic_only": True,
        "hardware_verified": False,
        "unbalanced": dataset.audit_sampling_mix(
            [{"path": "sft", "weight": 1.0}, {"path": "rollout", "weight": 1.0}], [2, 6], False
        ),
        "balanced": dataset.audit_sampling_mix(
            [{"path": "sft", "weight": 1.0}, {"path": "rollout", "weight": 1.0}], [2, 6], True
        ),
    }
    save_json(out / "sampling_mix.json", mix)
    _, weights = awr.compute_awr_weights(
        np.array([1, 1, 1, 1, -1, 0.2, 0.3, 0.4], dtype=np.float64),
        ["sft"] * 4 + ["rollout"] * 4,
        mode="filtered_positive",
        sft_target_share=0.75,
    )
    weights["synthetic"] = True
    save_json(out / "awr_weights.json", weights)
    asset = out / "synthetic_gaussians.ply"
    ply.generate_asset(asset, multi=True)
    report = ply.verify_graphdeco_ply_contract(asset)
    report.update({"synthetic": True, "hardware_verified": False, "dimensions_verified": False})
    save_json(out / "ply_contract.json", report)
    save_json(
        out / "demo_receipt.json",
        {
            "synthetic": True,
            "hardware_verified": False,
            "dimensions_verified": False,
            "robot_experiment": False,
            "ply_valid": report["valid"],
            "sampling_effective_unbalanced": mix["unbalanced"]["effective_shares"],
            "sampling_effective_balanced": mix["balanced"]["effective_shares"],
            "effective_sft_share": weights["effective_sft_share"],
        },
    )
    print("Synthetic offline demo completed. Outputs:", out)


if __name__ == "__main__":
    main()
