"""Read-only audit of RECAP/CFG training data mixes, advantage labels and config.

Pure offline Python/numpy (optional pandas only for .parquet).  It never runs a
policy, robot, server or GPU and does not replace real-robot/video validation.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import numpy as np

try:  # only used for optional .parquet support
    import pandas as pd  # type: ignore
except Exception:  # pragma: no cover
    pd = None


class AuditError(ValueError):
    def __init__(self, code, message):
        super().__init__(f"{code}: {message}")
        self.code = code


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AuditError("BAD_NUMBER", f"{name} must be numeric")
    v = float(value)
    if not math.isfinite(v):
        raise AuditError("NONFINITE", f"{name} is NaN/Inf")
    return v


def _vec8(value, name):
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 8:
        raise AuditError("BAD_8D_VECTOR", f"{name} must be length 8")
    a = np.asarray([_finite(v, name) for v in value], dtype=np.float64)
    if a.shape != (8,) or not np.isfinite(a).all():
        raise AuditError("BAD_8D_VECTOR", f"{name} must be finite length 8")
    return a


def _normalise_entries(train_data_paths, frame_counts, weights=None):
    if isinstance(train_data_paths, dict):
        raw = [{"path": k, "weight": v} for k, v in train_data_paths.items()]
    elif isinstance(train_data_paths, (list, tuple)):
        raw = list(train_data_paths)
    else:
        raise AuditError("BAD_DATA_PATHS", "train_data_paths must be a list or mapping")
    if not raw:
        raise AuditError("NO_DATA_PATHS", "train_data_paths is empty")
    if isinstance(frame_counts, dict):
        fc = [frame_counts.get(str(e.get("path")) if isinstance(e, dict) else str(e)) for e in raw]
    elif isinstance(frame_counts, (list, tuple, np.ndarray)):
        fc = list(frame_counts)
    else:
        raise AuditError("BAD_FRAME_COUNTS", "frame_counts must be a sequence")
    if len(fc) != len(raw):
        raise AuditError("FRAME_COUNT_LENGTH", "frame_counts length mismatch")
    if isinstance(weights, dict):
        default_weights = [
            weights.get(str(e.get("path")) if isinstance(e, dict) else str(e)) for e in raw
        ]
    elif isinstance(weights, (list, tuple, np.ndarray)):
        default_weights = list(weights)
    else:
        default_weights = [None] * len(raw)
    if len(default_weights) != len(raw):
        raise AuditError("WEIGHT_LENGTH", "weights length mismatch")
    entries = []
    for i, (e, n, w) in enumerate(zip(raw, fc, default_weights)):
        if isinstance(e, dict):
            path = e.get("path", e.get("dataset_path", e.get("data_path", e.get("name"))))
            ew = e.get("weight", e.get("sampling_weight", w))
        elif isinstance(e, (list, tuple)) and len(e) >= 2:
            path, ew = e[0], e[1]
        else:
            path = e
            ew = w
        if not isinstance(path, (str, Path)) or not str(path):
            raise AuditError("BAD_DATA_PATH", f"entry {i} lacks a path")
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) <= 0:
            raise AuditError("BAD_FRAME_COUNT", f"frame count {n!r} for {path}")
        weight = 1.0 if ew is None else _finite(ew, f"weight[{i}]")
        if weight < 0:
            raise AuditError("BAD_WEIGHT", f"weight[{i}] is negative")
        entries.append({"path": str(path), "weight": float(weight), "frame_count": int(n)})
    if sum(e["weight"] for e in entries) <= 0:
        raise AuditError("ZERO_TOTAL_WEIGHT", "all weights are zero")
    return entries


def audit_sampling_mix(train_data_paths, frame_counts, balance_dataset_weights):
    """Compare declared dataset weights with frame-count-driven effective mix."""
    if not isinstance(balance_dataset_weights, bool):
        raise AuditError("BAD_BALANCE_FLAG", "balance_dataset_weights must be bool")
    entries = _normalise_entries(train_data_paths, frame_counts)
    n = len(entries)
    weights = np.asarray([e["weight"] for e in entries], dtype=np.float64)
    frames = np.asarray([e["frame_count"] for e in entries], dtype=np.float64)
    declared = weights / weights.sum()
    balanced_raw = weights.copy()
    unbalanced_raw = weights * frames
    balanced = balanced_raw / balanced_raw.sum()
    unbalanced = unbalanced_raw / unbalanced_raw.sum()
    effective = balanced if balance_dataset_weights else unbalanced
    warnings = []
    for i, e in enumerate(entries):
        dev_pp = (effective[i] - declared[i]) * 100.0
        flag = abs(dev_pp) > 5.0
        e.update(
            {
                "declared_weight_share": float(declared[i]),
                "frame_share": float(frames[i] / frames.sum()),
                "balanced_share": float(balanced[i]),
                "unbalanced_share": float(unbalanced[i]),
                "effective_share": float(effective[i]),
                "deviation_pp": float(dev_pp),
                "weight_bias_over_5pct": bool(flag),
            }
        )
        if flag:
            warnings.append(
                {
                    "path": e["path"],
                    "deviation_pp": float(dev_pp),
                    "message": (
                        f"{e['path']} effective share {effective[i]:.3f} vs "
                        f"declared {declared[i]:.3f} ({dev_pp:+.2f} pp)"
                    ),
                }
            )
    mode_diff_pp = (unbalanced - balanced) * 100.0
    for i, e in enumerate(entries):
        e["balance_mode_difference_pp"] = float(mode_diff_pp[i])
    return {
        "balance_dataset_weights": bool(balance_dataset_weights),
        "entries": entries,
        "total_frames": int(frames.sum()),
        "effective_total": float(
            balanced_raw.sum() if balance_dataset_weights else unbalanced_raw.sum()
        ),
        "declared_weight_shares": [float(x) for x in declared],
        "balanced_shares": [float(x) for x in balanced],
        "unbalanced_shares": [float(x) for x in unbalanced],
        "effective_shares": [float(x) for x in effective],
        "weight_bias_over_5pct": bool(warnings),
        "warnings": warnings,
        "diagnostic_only": True,
        "hardware_verified": False,
    }


def _episode_id(rec, idx):
    for key in (
        "episode",
        "episode_id",
        "episode_name",
        "episode_index",
        "trajectory_id",
        "traj_id",
        "trajectory",
        "traj",
    ):
        if key in rec and rec[key] is not None:
            return str(rec[key])
    return f"__missing_episode_{idx}"


def _frame_order(rec, idx):
    for key in ("frame_index", "frame", "index", "step", "mono_ns", "timestamp", "t"):
        if key in rec and rec[key] is not None:
            v = rec[key]
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                return float(v)
    return float(idx)


def _source(rec):
    src = rec.get("source")
    if not isinstance(src, str) or not src.strip():
        raise AuditError("MISSING_SOURCE", "record source must be a non-empty string")
    return src.strip()


def _positive(rec):
    if "advantage_positive" in rec:
        v = rec["advantage_positive"]
        if not isinstance(v, (bool, np.bool_)):
            raise AuditError("BAD_ADVANTAGE_POSITIVE", "advantage_positive must be bool")
        return bool(v)
    if "advantage" in rec:
        return _finite(rec["advantage"], "advantage") > 0
    raise AuditError("MISSING_ADVANTAGE", "record needs advantage or advantage_positive")


def _stats(rows, total, source_total):
    count = len(rows)
    grips = np.asarray([r["grip_mm"] for r in rows], dtype=np.float64)
    if count:
        grip_stats = {
            "mean": float(np.mean(grips)),
            "median": float(np.median(grips)),
            "p10": float(np.percentile(grips, 10)),
            "p90": float(np.percentile(grips, 90)),
        }
        close = float(np.mean(grips < 2.0))
        hold = float(np.mean((grips >= 2.0) & (grips <= 20.0)))
        open_ = float(np.mean(grips > 20.0))
    else:
        grip_stats = {"mean": None, "median": None, "p10": None, "p90": None}
        close = hold = open_ = None
    # Jitter only between consecutive records in the same episode (never across).
    by_ep = defaultdict(list)
    for r in rows:
        by_ep[r["ep"]].append(r)
    diffs = []
    for ep_rows in by_ep.values():
        ep_rows = sorted(ep_rows, key=lambda r: r["order"])
        if len(ep_rows) >= 2:
            g = np.asarray([r["grip_mm"] for r in ep_rows], dtype=np.float64)
            diffs.extend(np.abs(np.diff(g)).tolist())
    jitter = float(np.percentile(np.asarray(diffs), 95)) if diffs else None
    return {
        "count": count,
        "share": (count / total) if total else 0.0,
        "share_within_source": (count / source_total) if source_total else 0.0,
        "grip_action_mm": grip_stats,
        "empty_grasp_close_ratio": close,
        "holding_ratio_2_20_mm": hold,
        "open_ratio_gt_20_mm": open_,
        "grip_step_jitter_p95_mm": jitter,
    }


def audit_advantage_records(records):
    """Validate records and stratify by source and advantage sign."""
    if not isinstance(records, (list, tuple)) or not records:
        raise AuditError("NO_RECORDS", "records must be a non-empty list")
    rows = []
    missing_episode = 0
    for i, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise AuditError("BAD_RECORD", f"record {i} is not an object")
        action = _vec8(rec.get("action"), f"records[{i}].action")
        _vec8(rec.get("state"), f"records[{i}].state")
        src = _source(rec)
        pos = _positive(rec)
        eid = _episode_id(rec, i)
        if eid.startswith("__missing_episode_"):
            missing_episode += 1
        rows.append(
            {
                "source": src,
                "positive": pos,
                "grip_mm": float(action[7] * 1000.0),
                "ep": eid,
                "order": _frame_order(rec, i),
                "record_index": i,
            }
        )
    total = len(rows)
    sources = sorted({r["source"] for r in rows})
    by_source = {}
    for src in sources:
        srows = [r for r in rows if r["source"] == src]
        pos = [r for r in srows if r["positive"]]
        neg = [r for r in srows if not r["positive"]]
        by_source[src] = {
            "count": len(srows),
            "share": len(srows) / total,
            "all": _stats(srows, total, len(srows)),
            "positive": _stats(pos, total, len(srows)),
            "negative": _stats(neg, total, len(srows)),
        }
    all_pos = [r for r in rows if r["positive"]]
    all_neg = [r for r in rows if not r["positive"]]
    overall = {
        "all": _stats(rows, total, total),
        "positive": _stats(all_pos, total, total),
        "negative": _stats(all_neg, total, total),
    }
    all_episodes = {r["ep"] for r in rows}
    return {
        "record_count": total,
        "episode_count": len(all_episodes),
        "missing_episode_count": missing_episode,
        "positive_count": len(all_pos),
        "negative_count": len(all_neg),
        "positive_ratio": len(all_pos) / total,
        "overall": overall,
        "by_source": by_source,
        "source_counts": {s: sum(1 for r in rows if r["source"] == s) for s in sources},
        "grip_jitter_p95_mm": overall["all"]["grip_step_jitter_p95_mm"],
        "empty_grasp_close_ratio": overall["all"]["empty_grasp_close_ratio"],
        "diagnostic_only": True,
        "hardware_verified": False,
    }


def _find_config_value(config, keys):
    if not isinstance(config, dict):
        return None
    for key in keys:
        if key in config:
            return config[key]
    for value in config.values():
        if isinstance(value, dict):
            found = _find_config_value(value, keys)
            if found is not None:
                return found
    return None


def _cfg_bool(config, keys, name):
    value = _find_config_value(config, keys)
    if value is None:
        return None
    if not isinstance(value, (bool, np.bool_)):
        raise AuditError("BAD_CONFIG_VALUE", f"{name} must be bool")
    return bool(value)


def _cfg_num(config, keys, name):
    value = _find_config_value(config, keys)
    if value is None:
        return None
    return _finite(value, name)


def audit_cfg_config(effective_config, mix_report, adv_report):
    """Heuristic CFG risk findings; diagnostic only."""
    if not isinstance(effective_config, dict):
        raise AuditError("BAD_CONFIG", "effective_config must be an object")
    if not isinstance(mix_report, dict) or not isinstance(adv_report, dict):
        raise AuditError("BAD_REPORT", "mix_report and adv_report must be objects")
    findings = []
    pos_only = _cfg_bool(
        effective_config, ("positive_only_conditional",), "positive_only_conditional"
    )
    guidance = _cfg_num(
        effective_config,
        ("cfgrl_guidance_scale", "cfg_guidance_scale", "guidance_scale"),
        "cfgrl_guidance_scale",
    )
    expert_only = _cfg_bool(effective_config, ("train_expert_only",), "train_expert_only")
    lr = _cfg_num(effective_config, ("learning_rate", "lr"), "learning_rate")
    pos_ratio = _finite(adv_report.get("positive_ratio"), "positive_ratio")
    if pos_only is True and pos_ratio > 0.75:
        findings.append(
            {
                "severity": "high",
                "code": "POSITIVE_ONLY_AND_HIGH_POSITIVE_RATIO",
                "evidence": {
                    "positive_only_conditional": True,
                    "positive_ratio": pos_ratio,
                    "threshold": 0.75,
                },
                "recommendation": (
                    "Include enough negative/failed rollouts or reduce "
                    "positive_only_conditional so unconditional and positive "
                    "conditioning remain distinguishable."
                ),
            }
        )
    if guidance is not None and guidance <= 1.0:
        findings.append(
            {
                "severity": "medium",
                "code": "CFG_GUIDANCE_NOT_EXTRAPOLATING",
                "evidence": {"cfgrl_guidance_scale": guidance, "threshold": 1.0},
                "recommendation": (
                    "With guidance <= 1.0 the negative branch is not "
                    "extrapolated; test >1.0 and verify action saturation."
                ),
            }
        )
    if expert_only is True and lr is not None and lr <= 1e-5:
        findings.append(
            {
                "severity": "medium",
                "code": "FROZEN_VLM_LOW_LR_POS_NEG_SEPARATION",
                "evidence": {"train_expert_only": True, "learning_rate": lr, "threshold": 1e-5},
                "recommendation": (
                    "Frozen VLM plus low LR can leave pos_vs_neg condition "
                    "separation untrained; inspect actual condition embeddings "
                    "and consider unfreezing or a higher LR."
                ),
            }
        )
    by_source = adv_report.get("by_source", {})
    sft = by_source.get("sft")
    base = None
    if isinstance(sft, dict):
        base = sft.get("all", {}).get("empty_grasp_close_ratio")
    if isinstance(base, (int, float)) and math.isfinite(float(base)):
        for src in ("auto_success", "assist_success", "human", "rollout", "policy"):
            node = by_source.get(src)
            if not isinstance(node, dict):
                continue
            stats = (
                node.get("positive")
                if node.get("positive", {}).get("count", 0)
                else node.get("all")
            )
            ratio = stats.get("empty_grasp_close_ratio") if isinstance(stats, dict) else None
            if isinstance(ratio, (int, float)) and math.isfinite(float(ratio)):
                if float(ratio) >= float(base) + 0.10:
                    findings.append(
                        {
                            "severity": "high",
                            "code": "GRIPPER_EMPTY_CLOSE_CONTAMINATION",
                            "evidence": {
                                "source": src,
                                "empty_close_ratio": float(ratio),
                                "sft_baseline": float(base),
                                "delta_pp": (float(ratio) - float(base)) * 100.0,
                            },
                            "recommendation": (
                                "Audit rollout/assist/human frames for empty "
                                "or clamped gripper actions (<2 mm); filter or "
                                "relabel before CFG fine-tuning."
                            ),
                        }
                    )
    if mix_report.get("weight_bias_over_5pct"):
        findings.append(
            {
                "severity": "medium",
                "code": "SAMPLING_WEIGHT_BIAS",
                "evidence": {"warnings": mix_report.get("warnings", [])},
                "recommendation": (
                    "Recompute/rebalance dataset weights; unbalanced "
                    "effective shares can over-sample one data source."
                ),
            }
        )
    summary = {
        "positive_ratio": pos_ratio,
        "positive_only_conditional": pos_only,
        "cfgrl_guidance_scale": guidance,
        "train_expert_only": expert_only,
        "learning_rate": lr,
        "sft_empty_grasp_close_ratio": base,
        "findings_count": len(findings),
        "high_count": sum(1 for f in findings if f["severity"] == "high"),
        "medium_count": sum(1 for f in findings if f["severity"] == "medium"),
    }
    return {
        "findings": findings,
        "summary": summary,
        "diagnostic_only": True,
        "hardware_verified": False,
    }


# ------------------------- offline loaders / CLI -------------------------


def _read_json(path):
    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        raise AuditError("JSON_MISSING", f"missing/empty JSON: {p}")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise AuditError("MALFORMED_JSON", f"{p}: {exc}") from exc


def load_training_config(path):
    obj = _read_json(path)
    if not isinstance(obj, dict):
        raise AuditError("BAD_TRAINING_CONFIG", "NERO_TRAINING.json must be an object")
    return obj


def _records_from_json_obj(obj):
    if isinstance(obj, list):
        return list(obj)
    if not isinstance(obj, dict):
        return []
    for key in ("records", "data", "samples"):
        if isinstance(obj.get(key), list):
            return list(obj[key])
    if isinstance(obj.get("episodes"), list):
        out = []
        for i, ep in enumerate(obj["episodes"]):
            if not isinstance(ep, dict):
                continue
            eid = ep.get("episode", ep.get("episode_id", f"episode_{i}"))
            recs = ep.get("records", ep.get("frames", ep.get("data")))
            if isinstance(recs, list):
                for r in recs:
                    if isinstance(r, dict):
                        r = dict(r)
                        r.setdefault("episode", eid)
                        out.append(r)
        return out
    # columnar dict
    if "action" in obj and "state" in obj:
        actions = np.asarray(obj["action"])
        states = np.asarray(obj["state"])
        if actions.ndim == 1 and actions.size == 8 and states.size == 8:
            return [obj]
        if actions.ndim >= 2 and actions.shape[-1] == 8:
            n = actions.shape[0]
            out = []
            for i in range(n):
                r = {"action": actions[i].tolist(), "state": states[i].tolist()}
                for key in (
                    "advantage",
                    "advantage_positive",
                    "source",
                    "episode",
                    "episode_id",
                    "frame_index",
                    "index",
                    "step",
                ):
                    if key in obj:
                        v = np.asarray(obj[key])
                        r[key] = v[i].item() if v.ndim else v.item()
                out.append(r)
            return out
    return []


def _load_json(path):
    return _records_from_json_obj(_read_json(path))


def _records_from_arrays(arrays, names):
    if "records" in arrays:
        recs = np.asarray(arrays["records"], dtype=object)
        return [dict(r) for r in recs.tolist()]
    if "action" not in arrays or "state" not in arrays:
        raise AuditError("NPZ_FIELDS_MISSING", "npz/npy needs action and state")
    action = np.asarray(arrays["action"])
    state = np.asarray(arrays["state"])
    if action.ndim < 2 or action.shape[-1] != 8:
        raise AuditError("BAD_8D_VECTOR", "action array must end in 8")
    if state.ndim < 2 or state.shape[-1] != 8:
        raise AuditError("BAD_8D_VECTOR", "state array must end in 8")
    if action.shape[0] != state.shape[0]:
        raise AuditError("LENGTH_MISMATCH", "action/state length mismatch")
    n = action.shape[0]
    out = []
    for i in range(n):
        r = {"action": action[i].tolist(), "state": state[i].tolist()}
        for key in (
            "advantage",
            "advantage_positive",
            "source",
            "episode",
            "episode_id",
            "frame_index",
            "index",
            "step",
        ):
            if key in arrays:
                arr = np.asarray(arrays[key])
                r[key] = arr[i].item() if arr.ndim else arr.item()
        out.append(r)
    return out


def _load_npz(path):
    try:
        with np.load(path, allow_pickle=True) as data:
            arrays = {k: data[k] for k in data.files}
    except Exception as exc:
        raise AuditError("NPZ_READ_FAILED", f"{path}: {exc}") from exc
    return _records_from_arrays(arrays, arrays.keys())


def _load_npy(path):
    try:
        arr = np.load(path, allow_pickle=True)
    except Exception as exc:
        raise AuditError("NPY_READ_FAILED", f"{path}: {exc}") from exc
    if isinstance(arr, np.ndarray) and arr.dtype.names:
        out = []
        for row in arr:
            out.append(
                {
                    name: row[name].item() if hasattr(row[name], "item") else row[name]
                    for name in arr.dtype.names
                }
            )
        return out
    if isinstance(arr, np.ndarray) and arr.dtype == object:
        return [dict(x) for x in arr.tolist() if isinstance(x, dict)]
    raise AuditError("NPY_UNSUPPORTED", "npy must be object/structured records")


def _load_parquet(path):
    if pd is None:
        raise AuditError("PARQUET_DEPENDENCY", "pandas/pyarrow not installed for .parquet")
    try:
        df = pd.read_parquet(path)
    except Exception as exc:
        raise AuditError("PARQUET_READ_FAILED", f"{path}: {exc}") from exc
    return df.to_dict(orient="records")


def _aux_advantage(path):
    """Return (field, values) for a standalone advantage .npy/.npz/.json file."""
    p = Path(path)
    try:
        if p.suffix.lower() == ".npy":
            arr = np.load(p, allow_pickle=True)
            if arr.ndim == 1 and len(arr):
                if arr.dtype == bool:
                    return "advantage_positive", [bool(x) for x in arr.tolist()]
                if np.issubdtype(arr.dtype, np.number) and np.isfinite(arr).all():
                    return "advantage", [float(x) for x in arr.tolist()]
        if p.suffix.lower() == ".npz":
            with np.load(p, allow_pickle=True) as data:
                for key in ("advantage", "advantages", "adv"):
                    if key in data:
                        arr = np.asarray(data[key])
                        if arr.ndim == 1 and np.isfinite(arr).all():
                            return "advantage", [float(x) for x in arr.tolist()]
                for key in ("advantage_positive", "advantages_positive"):
                    if key in data:
                        arr = np.asarray(data[key])
                        if arr.ndim == 1:
                            return "advantage_positive", [bool(x) for x in arr.tolist()]
        if p.suffix.lower() == ".json":
            obj = _read_json(p)
            if isinstance(obj, dict):
                for key in ("advantage", "advantages", "adv"):
                    if isinstance(obj.get(key), list):
                        return "advantage", [float(x) for x in obj[key]]
                for key in ("advantage_positive", "advantages_positive"):
                    if isinstance(obj.get(key), list):
                        return "advantage_positive", [bool(x) for x in obj[key]]
    except Exception:
        return None
    return None


def load_records_from_path(path):
    p = Path(path)
    if not p.exists():
        raise AuditError("DATA_PATH_MISSING", f"data path missing: {p}")
    files = []
    if p.is_dir():
        for suffix in (".json", ".npz", ".npy", ".parquet"):
            files.extend(sorted(p.rglob(f"*{suffix}")))
        files = sorted(set(files))
        records = []
        aux = []
        for f in files:
            if f.name in ("metadata.json", "summary.json", "NERO_TRAINING.json"):
                continue
            part = None
            try:
                part = load_records_from_path(f)
            except AuditError:
                av = _aux_advantage(f)
                if av is not None:
                    aux.append(av)
                    continue
                raise
            if part:
                records.extend(part)
            else:
                av = _aux_advantage(f)
                if av is not None:
                    aux.append(av)
        if not records and aux:
            raise AuditError(
                "NO_RECORDS", f"only advantage arrays, no action/state records under {p}"
            )
        if aux:
            field, values = aux[0]
            if len(values) != len(records):
                raise AuditError(
                    "ADVANTAGE_LENGTH_MISMATCH",
                    f"advantage length {len(values)} != records {len(records)}",
                )
            for r, val in zip(records, values):
                r.setdefault(field, val)
        return records
    suffix = p.suffix.lower()
    if suffix == ".json":
        return _load_json(p)
    if suffix == ".npz":
        return _load_npz(p)
    if suffix == ".npy":
        return _load_npy(p)
    if suffix == ".parquet":
        return _load_parquet(p)
    raise AuditError("UNSUPPORTED_DATA_FILE", f"unsupported file {p}")


def _config_entries(config, config_path, data_dirs):
    paths = _find_config_value(config, ("train_data_paths", "data_paths", "datasets"))
    weights = _find_config_value(config, ("dataset_weights", "weights"))
    frames = _find_config_value(config, ("frame_counts", "frame_count"))
    entries = []
    base = Path(config_path).parent if config_path else Path(".")
    if isinstance(paths, dict):
        path_items = [{"path": k, "weight": v} for k, v in paths.items()]
    elif isinstance(paths, list):
        path_items = paths
    else:
        path_items = []
    for i, p in enumerate(path_items):
        if isinstance(p, dict):
            path = p.get("path", p.get("data_path"))
            w = p.get("weight", p.get("sampling_weight"))
            n = p.get("frame_count")
        else:
            path = p
            w = None
            n = None
        if path is None:
            continue
        pp = Path(path)
        if not pp.is_absolute():
            pp = base / pp
        if w is None and isinstance(weights, list) and i < len(weights):
            w = weights[i]
        if w is None and isinstance(weights, dict):
            w = weights.get(str(path))
        if n is None and isinstance(frames, list) and i < len(frames):
            n = frames[i]
        entries.append({"path": str(pp), "weight": w, "frame_count": n})
    if data_dirs:
        entries = []
        for d in data_dirs:
            entries.append({"path": str(Path(d)), "weight": 1.0, "frame_count": None})
    return entries


def _md(report):
    lines = [
        "# RECAP/CFG dataset audit",
        "",
        "> diagnostic_only=true, hardware_verified=false. "
        "Data/config diagnosis only; not a real-robot success verdict.",
        "",
    ]
    mix = report["sampling_mix"]
    lines += [
        "## Sampling mix",
        "",
        f"balance_dataset_weights={mix['balance_dataset_weights']}; "
        f"weight_bias_over_5pct={mix['weight_bias_over_5pct']}",
        "",
        "| path | weight | frames | declared | effective | delta_pp |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for e in mix["entries"]:
        lines.append(
            f"| {e['path']} | {e['weight']:.4g} | {e['frame_count']} | "
            f"{e['declared_weight_share']:.4f} | {e['effective_share']:.4f} | "
            f"{e['deviation_pp']:+.2f} |"
        )
    if mix.get("warnings"):
        lines += ["", "Warnings:"]
        lines += [f"- {w['message']}" for w in mix["warnings"]]
    adv = report["advantage"]
    lines += [
        "",
        "## Advantage layers",
        "",
        "| source | sign | count | share | mean_mm | p10 | p90 | <2mm | 2-20mm | >20mm | jitter_p95 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for src, node in adv["by_source"].items():
        for sign in ("positive", "negative", "all"):
            s = node[sign]
            g = s["grip_action_mm"]
            lines.append(
                f"| {src} | {sign} | {s['count']} | {s['share']:.4f} | "
                f"{g['mean'] if g['mean'] is not None else 'n/a'} | "
                f"{g['p10'] if g['p10'] is not None else 'n/a'} | "
                f"{g['p90'] if g['p90'] is not None else 'n/a'} | "
                f"{s['empty_grasp_close_ratio'] if s['empty_grasp_close_ratio'] is not None else 'n/a'} | "
                f"{s['holding_ratio_2_20_mm'] if s['holding_ratio_2_20_mm'] is not None else 'n/a'} | "
                f"{s['open_ratio_gt_20_mm'] if s['open_ratio_gt_20_mm'] is not None else 'n/a'} | "
                f"{s['grip_step_jitter_p95_mm'] if s['grip_step_jitter_p95_mm'] is not None else 'n/a'} |"
            )
    cfg = report["cfg"]
    lines += [
        "",
        "## Findings",
        "",
        "| severity | code | evidence | recommendation |",
        "|---|---|---|---|",
    ]
    for f in cfg["findings"]:
        lines.append(
            f"| {f['severity']} | {f['code']} | {json.dumps(f['evidence'])} | "
            f"{f['recommendation']} |"
        )
    if not cfg["findings"]:
        lines.append("| info | NO_FINDINGS | {} | No configured CFG risk heuristic fired. |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--training-config")
    ap.add_argument("--data-dir", action="append", default=[])
    ap.add_argument("--balance-dataset-weights", action="store_true", default=None)
    ap.add_argument("--output-json")
    ap.add_argument("--output-md")
    args = ap.parse_args(argv)
    try:
        config = {}
        if args.training_config:
            config = load_training_config(args.training_config)
        entries = _config_entries(config, args.training_config, args.data_dir)
        if not entries:
            raise AuditError("NO_DATA", "provide --data-dir or train_data_paths in config")
        records = []
        counts = []
        for e in entries:
            recs = load_records_from_path(e["path"])
            records.extend(recs)
            counts.append(int(e.get("frame_count") or len(recs)))
        if not records:
            raise AuditError("NO_RECORDS", "no records loaded")
        entries = [
            {"path": e["path"], "weight": e.get("weight"), "frame_count": counts[i]}
            for i, e in enumerate(entries)
        ]
        balance_cfg = _find_config_value(config, ("balance_dataset_weights",))
        if balance_cfg is not None and not isinstance(balance_cfg, (bool, np.bool_)):
            raise AuditError("BAD_CONFIG_VALUE", "balance_dataset_weights must be bool")
        balance = (
            args.balance_dataset_weights
            if args.balance_dataset_weights is not None
            else bool(balance_cfg)
            if balance_cfg is not None
            else False
        )
        mix = audit_sampling_mix(entries, counts, balance)
        adv = audit_advantage_records(records)
        cfg = audit_cfg_config(config, mix, adv)
        report = {
            "format": 1,
            "diagnostic_only": True,
            "hardware_verified": False,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "training_config": args.training_config,
            "data_entries": entries,
            "record_count": len(records),
            "sampling_mix": mix,
            "advantage": adv,
            "cfg": cfg,
        }
        if args.output_json:
            p = Path(args.output_json)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if args.output_md:
            p = Path(args.output_md)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(_md(report), encoding="utf-8")
        if not args.output_json and not args.output_md:
            print(json.dumps(report, indent=2), flush=True)
        return 0
    except (AuditError, ValueError, OSError) as exc:
        print(f"error: {exc}", flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
