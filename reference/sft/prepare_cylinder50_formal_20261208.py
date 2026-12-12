# Historical reference snapshot; see reference/sft/README.md before use.
"""Build a complete task dataset; raw demonstrations remain unchanged."""

from pathlib import Path
import csv, json, hashlib, random, time, os

ROOT = Path(os.environ["NERO_PROJECT_ROOT"]).resolve()
RUN = ROOT / "runs/train/pi05_cylinder_insert_50eps_frozen_language_120k_20261208"
DATA = RUN / "data/cylinder_insert_50"
TASK = "Pick up the cylinder and insert it fully into the matching hole, then release it."


def write(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    import numpy as np, cv2
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    assert not DATA.exists(), "Refusing to overwrite an existing derived dataset"
    for name in ("data", "artifacts", "logs", "configs", "cache", "tmp"):
        (RUN / name).mkdir(parents=True, exist_ok=True)
    episodes = []
    hashes = {}
    rng = random.Random(20261208)
    for batch in ("batch_a", "batch_b"):
        root = ROOT / "runs/demonstrations/cylinder_insert" / batch
        summary = json.loads((root / "summary.json").read_text())
        assert summary["checks_passed"] and summary["task"] == TASK
        assert (root / "follow_api.txt").read_text().strip() == "move_js"
        with (root / "aligned.csv").open() as f:
            rows = list(csv.DictReader(f))
        with (root / "episodes.csv").open() as f:
            eps = list(csv.DictReader(f))
        held = set(rng.sample(range(len(eps)), 2 if len(eps) == 20 else 3))
        hashes[batch] = {
            n: hashlib.sha256((root / n).read_bytes()).hexdigest()
            for n in (
                "episodes.csv",
                "aligned.csv",
                "summary.json",
                "follow_api.txt",
                "markers.jsonl",
            )
        }
        for j, ep in enumerate(eps):
            assert ep["success"] == "1"
            lo, hi = int(ep["start_index"]), int(ep["end_index"])
            selected = rows[lo : hi + 1]
            assert len(selected) == int(ep["samples"])
            # Dropping a row would silently change the time axis: fail rather than do that.
            assert all(r["accepted"] == "True" for r in selected), (batch, j, "unaccepted row")
            t = np.array([int(r["t_ns"]) for r in selected], np.int64)
            assert np.all(np.diff(t) > 0) and np.max(np.diff(t)) < 50_000_000
            states = np.asarray(
                [
                    [float(r[f"q{k}_rad"]) for k in range(1, 8)] + [float(r["grip_fb_m"])]
                    for r in selected
                ],
                np.float32,
            )
            actions = np.asarray(
                [
                    [float(r[f"action{k}_rad"]) for k in range(1, 8)] + [float(r["grip_cmd_m"])]
                    for r in selected
                ],
                np.float32,
            )
            assert (
                states.shape == actions.shape == (len(selected), 8)
                and np.isfinite(states).all()
                and np.isfinite(actions).all()
            )
            for r in selected:
                for cam in ("external", "wrist"):
                    assert (root / r[cam + "_image"]).is_file()
            episodes.append(
                {
                    "source_root": str(root),
                    "source_episode": int(ep["episode"]),
                    "source_batch": batch,
                    "split": "val" if j in held else "train",
                    "rows": selected,
                    "states": states,
                    "actions": actions,
                    "source_start_index": lo,
                    "source_end_index": hi,
                }
            )
    assert len(episodes) == 50
    episodes.sort(key=lambda e: e["split"] == "val")
    assert sum(e["split"] == "train" for e in episodes) == 45
    features = {
        "observation.images.external": {
            "dtype": "video",
            "shape": (360, 640, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.images.wrist": {
            "dtype": "video",
            "shape": (300, 480, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (8,),
            "names": [f"joint{i}" for i in range(1, 8)] + ["gripper"],
        },
        "action": {
            "dtype": "float32",
            "shape": (8,),
            "names": [f"joint{i}" for i in range(1, 8)] + ["gripper"],
        },
    }
    ds = LeRobotDataset.create(
        repo_id="local/nero_cylinder_insert_50_20261208",
        fps=30,
        features=features,
        root=DATA,
        robot_type="nero7_single_arm",
        use_videos=True,
        vcodec="h264",
        encoder_threads=4,
        streaming_encoding=True,
    )
    manifest = []
    total = 0
    for index, ep in enumerate(episodes):
        root = Path(ep["source_root"])
        started = time.monotonic()
        for i, row in enumerate(ep["rows"]):
            frame = {"observation.state": ep["states"][i], "action": ep["actions"][i], "task": TASK}
            for cam, size in (("external", (640, 360)), ("wrist", (480, 300))):
                image = cv2.imread(str(root / row[cam + "_image"]))
                assert image is not None
                image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
                frame["observation.images." + cam] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            ds.add_frame(frame)
        ds.save_episode(parallel_encoding=False)
        total += len(ep["rows"])
        row = {k: v for k, v in ep.items() if k not in ("rows", "states", "actions")}
        row.update(dataset_episode=index, frames=len(ep["rows"]))
        manifest.append(row)
        write(
            RUN / "artifacts/conversion_progress.json",
            {
                "episodes_done": index + 1,
                "episodes_total": 50,
                "frames_done": total,
                "last_episode_seconds": time.monotonic() - started,
            },
        )
        print(
            json.dumps(
                {
                    "converted_episode": index,
                    "split": ep["split"],
                    "frames": len(ep["rows"]),
                    "seconds": time.monotonic() - started,
                }
            ),
            flush=True,
        )
    ds.finalize()
    info = json.loads((DATA / "meta/info.json").read_text())
    assert info["total_episodes"] == 50 and info["total_frames"] == total
    stats = json.loads((DATA / "meta/stats.json").read_text())
    for key, field in (("observation.state", "states"), ("action", "actions")):
        a = np.concatenate([ep[field] for ep in episodes if ep["split"] == "train"]).astype(
            np.float64
        )
        stats[key] = {
            "min": a.min(0).tolist(),
            "max": a.max(0).tolist(),
            "mean": a.mean(0).tolist(),
            "std": a.std(0).tolist(),
            "count": [len(a)],
        }
        for q in (0.01, 0.1, 0.5, 0.9, 0.99):
            stats[key][f"q{round(q * 100):02d}"] = np.quantile(a, q, axis=0).tolist()
    write(DATA / "meta/stats.json", stats)
    for batch, files in hashes.items():
        for name, sha in files.items():
            assert (
                hashlib.sha256(
                    (ROOT / "runs/demonstrations/cylinder_insert" / batch / name).read_bytes()
                ).hexdigest()
                == sha
            )
    split = {
        "task": TASK,
        "train_episodes": list(range(45)),
        "eval_episodes": list(range(45, 50)),
        "train_frames": sum(e["frames"] for e in manifest if e["split"] == "train"),
        "eval_frames": sum(e["frames"] for e in manifest if e["split"] == "val"),
        "method": "seeded holdout of 2 episodes from the first batch and 3 from the second; held-out episodes stored last for official episode split",
        "normalization_stats_train_only": True,
        "episodes": manifest,
        "source_hashes": hashes,
        "follow_api": "move_js",
        "fps": 30,
        "state_action_units": "7 joints rad + gripper opening m",
    }
    write(RUN / "artifacts/train_eval_split.json", split)
    write(
        RUN / "artifacts/prepared.json",
        {
            "complete": True,
            "dataset": str(DATA),
            "episodes": 50,
            "frames": total,
            "train_episodes": 45,
            "eval_episodes": 5,
            "task": TASK,
            "source_hashes_unchanged": True,
        },
    )
    (RUN / "TASK_PROMPT.txt").write_text(TASK + "\n", encoding="utf-8")
    print("PREPARATION_COMPLETE " + json.dumps({"frames": total, "dataset": str(DATA)}), flush=True)


if __name__ == "__main__":
    main()
