"""Read-only kinematic diagnostics for recap policy rollouts.

Pure offline Python/numpy.  It never runs a policy, robot, server or GPU and
does not replace human video-based success judgement.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

RAD2DEG = 180.0 / math.pi
DEFAULT_CHUNK = 50


class DiagnosisError(ValueError):
    def __init__(self, code, message, path=None):
        where = f" ({path})" if path is not None else ""
        super().__init__(f"{code}: {message}{where}")
        self.code = code
        self.path = path


def _finite(value, name, path=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DiagnosisError("NONFINITE_OR_MISSING", f"{name} is not numeric", path)
    v = float(value)
    if not math.isfinite(v):
        raise DiagnosisError("NONFINITE_OR_MISSING", f"{name} is NaN/Inf", path)
    return v


def _vector8(value, name, path=None, required=True):
    if value is None:
        if required:
            raise DiagnosisError("MISSING_FIELD", f"{name} is missing", path)
        return None
    if not isinstance(value, list) or len(value) < 8:
        raise DiagnosisError("BAD_VECTOR", f"{name} must be a length-8 list", path)
    vals = np.asarray([_finite(v, name, path) for v in value[:8]], dtype=np.float64)
    if len(vals) != 8 or not np.isfinite(vals).all():
        raise DiagnosisError("BAD_VECTOR", f"{name} has non-finite values", path)
    return vals


def _int(value, name, path=None, required=True):
    if value is None and not required:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise DiagnosisError("BAD_INT", f"{name} must be an int", path)
    return int(value)


def _stats(a):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"rms": None, "median": None, "p95": None, "max": None, "n": 0}
    return {
        "rms": float(np.sqrt(np.mean(a * a))),
        "median": float(np.median(a)),
        "p95": float(np.percentile(a, 95)),
        "max": float(np.max(a)),
        "n": int(a.size),
    }


def _pct(a, q):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    a = a[np.isfinite(a)]
    return float(np.percentile(a, q)) if a.size else None


def _steps_and_speeds(vals, times):
    if len(vals) < 2:
        return np.zeros((0, 7)), np.zeros((0, 7))
    d = np.abs(np.diff(vals[:, :7], axis=0)) * RAD2DEG
    dt = np.diff(np.asarray(times, dtype=np.float64)) / 1e9
    if np.any(dt <= 0) or not np.isfinite(dt).all():
        raise DiagnosisError("NONPOSITIVE_TIME", "command mono_ns must strictly increase")
    return d, d / dt[:, None]


def _joint_stats(steps, speeds, jitter_count, jitter_denom):
    out = {}
    n = steps.shape[0]
    step_cols = []
    speed_cols = []
    for j in range(7):
        if n:
            s = steps[:, j]
            v = speeds[:, j]
            step_cols.append(
                {
                    "rms": float(np.sqrt(np.mean(s * s))),
                    "p95": float(np.percentile(s, 95)),
                    "max": float(np.max(s)),
                    "n": int(n),
                }
            )
            speed_cols.append(
                {
                    "rms": float(np.sqrt(np.mean(v * v))),
                    "p95": float(np.percentile(v, 95)),
                    "max": float(np.max(v)),
                    "n": int(n),
                }
            )
        else:
            step_cols.append({"rms": None, "p95": None, "max": None, "n": 0})
            speed_cols.append({"rms": None, "p95": None, "max": None, "n": 0})
    for j in range(7):
        rate = float(jitter_count[j] / jitter_denom) if jitter_denom else None
        out[f"joint{j + 1}"] = {
            "step_deg": step_cols[j],
            "speed_deg_s": speed_cols[j],
            "jitter_rate": rate,
            "jitter_count": int(jitter_count[j]),
            "jitter_denominator": int(jitter_denom),
        }
    return out


def _jitter_counts(deltas, threshold_deg):
    # deltas: (N-1,7) signed; count adjacent reversals whose current step > threshold.
    counts = np.zeros(7, dtype=np.int64)
    denom = max(0, len(deltas) - 1)
    for j in range(7):
        for k in range(1, len(deltas)):
            if deltas[k, j] * deltas[k - 1, j] < 0 and abs(deltas[k, j]) > threshold_deg:
                counts[j] += 1
    return counts, denom


def _empty_samples():
    return {
        "duration_s": 0.0,
        "obs_count": 0,
        "cmd_count": 0,
        "policy_time_s": 0.0,
        "human_time_s": 0.0,
        "idle_time_s": 0.0,
        "policy_rows": 0,
        "human_rows": 0,
        "raw_steps_deg": np.zeros((0, 7)),
        "raw_speeds_deg_s": np.zeros((0, 7)),
        "pos_steps_deg": np.zeros((0, 7)),
        "pos_speeds_deg_s": np.zeros((0, 7)),
        "raw_jitter_count": np.zeros(7, dtype=np.int64),
        "raw_jitter_denom": 0,
        "pos_jitter_count": np.zeros(7, dtype=np.int64),
        "pos_jitter_denom": 0,
        "chunk_jumps_deg": np.zeros(0),
        "boundary_detection": "none",
        "chunk_steps": None,
        "stall_duration_s": 0.0,
        "stall_windows": 0,
        "tracking_diffs_deg": np.zeros((0, 7)),
        "grip_diffs_mm": np.zeros(0),
        "tracking_last_command": 0,
        "tracking_nearest": 0,
        "tracking_unaligned": 0,
        "grip_measured_mm": np.zeros(0),
        "grip_raw_mm": np.zeros(0),
        "grip_raw_deltas_mm": np.zeros(0),
        "grip_transitions": 0,
        "grip_first_close_fracs": [],
        "grip_final_2s_not_released": [],
        "grip_final_2s_min_mms": [],
        "grip_close_mm": 18.0,
        "grip_open_mm": 35.0,
    }


def _merge_samples(items):
    out = _empty_samples()
    for s in items:
        for key in (
            "duration_s",
            "obs_count",
            "cmd_count",
            "policy_time_s",
            "human_time_s",
            "idle_time_s",
            "policy_rows",
            "human_rows",
            "raw_jitter_denom",
            "pos_jitter_denom",
            "stall_duration_s",
            "stall_windows",
            "tracking_last_command",
            "tracking_nearest",
            "tracking_unaligned",
            "grip_transitions",
        ):
            out[key] = out[key] + s.get(key, 0)
        for key in (
            "raw_steps_deg",
            "raw_speeds_deg_s",
            "pos_steps_deg",
            "pos_speeds_deg_s",
            "chunk_jumps_deg",
            "tracking_diffs_deg",
            "grip_diffs_mm",
            "grip_measured_mm",
            "grip_raw_mm",
            "grip_raw_deltas_mm",
        ):
            a = s.get(key)
            out[key] = np.concatenate([out[key], np.asarray(a)]) if a is not None else out[key]
        out["raw_jitter_count"] = out["raw_jitter_count"] + s.get("raw_jitter_count", np.zeros(7))
        out["pos_jitter_count"] = out["pos_jitter_count"] + s.get("pos_jitter_count", np.zeros(7))
        det = s.get("boundary_detection")
        if out["boundary_detection"] == "none":
            out["boundary_detection"] = det
        elif det != out["boundary_detection"]:
            out["boundary_detection"] = "mixed"
        if out["chunk_steps"] is None:
            out["chunk_steps"] = s.get("chunk_steps")
        out["grip_first_close_fracs"].extend(s.get("grip_first_close_fracs", []))
        out["grip_final_2s_not_released"].extend(s.get("grip_final_2s_not_released", []))
        out["grip_final_2s_min_mms"].extend(s.get("grip_final_2s_min_mms", []))
        out["grip_close_mm"] = s.get("grip_close_mm", out["grip_close_mm"])
        out["grip_open_mm"] = s.get("grip_open_mm", out["grip_open_mm"])
    return out


def _metrics_from_samples(s):
    duration = float(s["duration_s"])
    ptime = float(s["policy_time_s"])
    htime = float(s["human_time_s"])
    itime = float(s["idle_time_s"])
    active = ptime + htime
    policy_ratio = (ptime / active) if active > 0 else 0.0
    human_ratio = (htime / active) if active > 0 else 0.0
    idle_ratio = (itime / (active + itime)) if (active + itime) > 0 else 0.0
    total_rows = s["policy_rows"] + s["human_rows"]
    raw_j = _joint_stats(
        s["raw_steps_deg"], s["raw_speeds_deg_s"], s["raw_jitter_count"], s["raw_jitter_denom"]
    )
    pos_j = _joint_stats(
        s["pos_steps_deg"], s["pos_speeds_deg_s"], s["pos_jitter_count"], s["pos_jitter_denom"]
    )

    def max_over_joint(js, group, field=None):
        vals = []
        for j in range(7):
            node = js[f"joint{j + 1}"][group]
            v = node if field is None else node[field]
            if v is not None:
                vals.append(v)
        return float(max(vals)) if vals else None

    chunk = _stats(s["chunk_jumps_deg"])
    td = np.asarray(s["tracking_diffs_deg"], dtype=np.float64)
    if td.size:
        tracking_med = [float(np.median(td[:, j])) for j in range(7)]
        tracking_p95 = [float(np.percentile(td[:, j], 95)) for j in range(7)]
    else:
        tracking_med = [None] * 7
        tracking_p95 = [None] * 7
    grip_diff = _stats(s["grip_diffs_mm"])
    gm = np.asarray(s["grip_measured_mm"], dtype=np.float64)
    gr = np.asarray(s["grip_raw_mm"], dtype=np.float64)
    grd = np.asarray(s["grip_raw_deltas_mm"], dtype=np.float64)
    firsts = [x for x in s["grip_first_close_fracs"] if x is not None]
    not_rel = [bool(x) for x in s["grip_final_2s_not_released"] if x is not None]
    fmins = [x for x in s["grip_final_2s_min_mms"] if x is not None]
    return {
        "duration_s": duration,
        "obs_count": int(s["obs_count"]),
        "cmd_count": int(s["cmd_count"]),
        "policy_ratio": float(policy_ratio),
        "human_ratio": float(human_ratio),
        "idle_ratio": float(idle_ratio),
        "policy_time_s": ptime,
        "human_time_s": htime,
        "idle_time_s": itime,
        "policy_row_ratio": (s["policy_rows"] / total_rows) if total_rows else 0.0,
        "human_row_ratio": (s["human_rows"] / total_rows) if total_rows else 0.0,
        "joints": {"raw_goal": raw_j, "position": pos_j},
        "raw_goal_max": {
            "step_rms_deg": max_over_joint(raw_j, "step_deg", "rms"),
            "step_p95_deg": max_over_joint(raw_j, "step_deg", "p95"),
            "step_max_deg": max_over_joint(raw_j, "step_deg", "max"),
            "speed_rms_deg_s": max_over_joint(raw_j, "speed_deg_s", "rms"),
            "speed_p95_deg_s": max_over_joint(raw_j, "speed_deg_s", "p95"),
            "speed_max_deg_s": max_over_joint(raw_j, "speed_deg_s", "max"),
            "jitter_rate": max_over_joint(raw_j, "jitter_rate"),
        },
        "position_max": {
            "step_rms_deg": max_over_joint(pos_j, "step_deg", "rms"),
            "step_p95_deg": max_over_joint(pos_j, "step_deg", "p95"),
            "step_max_deg": max_over_joint(pos_j, "step_deg", "max"),
            "speed_rms_deg_s": max_over_joint(pos_j, "speed_deg_s", "rms"),
            "speed_p95_deg_s": max_over_joint(pos_j, "speed_deg_s", "p95"),
            "speed_max_deg_s": max_over_joint(pos_j, "speed_deg_s", "max"),
            "jitter_rate": max_over_joint(pos_j, "jitter_rate"),
        },
        "chunk_boundary": {
            "detection": s["boundary_detection"],
            "chunk_steps": s["chunk_steps"],
            "count": int(chunk["n"]),
            "jump_deg": chunk,
        },
        "stall_ratio": (float(s["stall_duration_s"] / duration) if duration > 0 else 0.0),
        "stall_duration_s": float(s["stall_duration_s"]),
        "stall_windows": int(s["stall_windows"]),
        "tracking": {
            "aligned_last_command": int(s["tracking_last_command"]),
            "aligned_nearest": int(s["tracking_nearest"]),
            "unaligned": int(s["tracking_unaligned"]),
            "median_deg": tracking_med,
            "p95_deg": tracking_p95,
            "grip_diff_mm": grip_diff,
        },
        "gripper": {
            "measured_min_mm": float(np.min(gm)) if gm.size else None,
            "measured_max_mm": float(np.max(gm)) if gm.size else None,
            "raw_min_mm": float(np.min(gr)) if gr.size else None,
            "raw_max_mm": float(np.max(gr)) if gr.size else None,
            "transitions": int(s["grip_transitions"]),
            "first_close_fraction": (float(np.median(firsts)) if firsts else None),
            "final_2s_min_grip_mm": (float(np.median(fmins)) if fmins else None),
            "final_2s_not_released": (
                bool(not_rel[0])
                if len(not_rel) == 1
                else (float(np.mean(not_rel)) if not_rel else None)
            ),
            "raw_goal_jitter_p95_mm": (float(np.percentile(np.abs(grd), 95)) if grd.size else None),
            "close_mm": float(s["grip_close_mm"]),
            "open_mm": float(s["grip_open_mm"]),
        },
    }


def load_episode(path):
    path = Path(path)
    tl = path / "timeline.jsonl"
    if not tl.is_file():
        raise DiagnosisError("TIMELINE_MISSING", "timeline.jsonl missing", path)
    meta = {}
    mp = path / "metadata.json"
    if mp.is_file():
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
            if not isinstance(meta, dict):
                raise ValueError("metadata is not an object")
        except Exception as exc:
            raise DiagnosisError("MALFORMED_METADATA", str(exc), mp) from exc
    summary = {}
    sp = path / "summary.json"
    if sp.is_file():
        try:
            summary = json.loads(sp.read_text(encoding="utf-8"))
            if not isinstance(summary, dict):
                raise ValueError("summary is not an object")
        except Exception as exc:
            raise DiagnosisError("MALFORMED_SUMMARY", str(exc), sp) from exc
    rows = []
    try:
        lines = tl.read_text(encoding="utf-8").splitlines()
    except Exception as exc:
        raise DiagnosisError("TIMELINE_READ_FAILED", str(exc), tl) from exc
    for lineno, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except Exception as exc:
            raise DiagnosisError("MALFORMED_JSON", f"line {lineno}: {exc}", tl) from exc
        if not isinstance(row, dict):
            raise DiagnosisError("MALFORMED_JSON", f"line {lineno}: not an object", tl)
        for key in ("mono_ns", "stream", "mode"):
            if key not in row:
                raise DiagnosisError("MISSING_FIELD", f"line {lineno}: {key}", tl)
        mono = _int(row["mono_ns"], f"line {lineno} mono_ns", tl)
        stream = row["stream"]
        mode = row["mode"]
        if stream not in ("observation", "command", "event"):
            raise DiagnosisError("BAD_STREAM", f"line {lineno}: {stream!r}", tl)
        if not isinstance(mode, str) or not mode.strip():
            raise DiagnosisError("BAD_MODE", f"line {lineno}: {mode!r}", tl)
        item = {"mono_ns": mono, "stream": stream, "mode": mode, "segment": row.get("segment")}
        if stream == "observation":
            if row.get("measured") is not None:
                item["measured"] = _vector8(row.get("measured"), f"line {lineno} measured", tl)
            elif mode == "policy":
                raise DiagnosisError("MISSING_FIELD", f"line {lineno}: measured", tl)
            lc = row.get("last_command")
            if isinstance(lc, int) and not isinstance(lc, bool):
                item["last_command_index"] = int(lc)
            elif lc is not None:
                item["last_command"] = _vector8(
                    lc, f"line {lineno} last_command", tl, required=False
                )
            if mode == "policy":
                item["index"] = _int(row.get("index"), f"line {lineno} index", tl)
        elif stream == "command":
            if mode == "policy":
                item["position"] = _vector8(row.get("position"), f"line {lineno} position", tl)
                item["raw_goal"] = _vector8(row.get("raw_goal"), f"line {lineno} raw_goal", tl)
                item["index"] = _int(row.get("index"), f"line {lineno} index", tl)
            else:
                if row.get("position") is not None:
                    item["position"] = _vector8(
                        row.get("position"), f"line {lineno} position", tl, required=False
                    )
                if row.get("raw_goal") is not None:
                    item["raw_goal"] = _vector8(
                        row.get("raw_goal"), f"line {lineno} raw_goal", tl, required=False
                    )
            pc = row.get("policy_chunk")
            if pc is not None and not isinstance(pc, (dict, int, str, float)):
                raise DiagnosisError("BAD_POLICY_CHUNK", f"line {lineno}: {pc!r}", tl)
            item["policy_chunk"] = pc
        else:
            kind = row.get("kind")
            if not isinstance(kind, str):
                raise DiagnosisError("MISSING_FIELD", f"line {lineno}: kind", tl)
            item["kind"] = kind
        rows.append(item)
    if not rows:
        raise DiagnosisError("EMPTY_TIMELINE", "timeline has no rows", tl)
    rows.sort(key=lambda r: r["mono_ns"])
    policy = [r for r in rows if r["mode"] == "policy"]
    if not policy:
        raise DiagnosisError("NO_POLICY_DATA", "no policy-mode rows", tl)
    obs = [r for r in policy if r["stream"] == "observation" and "measured" in r]
    cmd = [r for r in policy if r["stream"] == "command" and "position" in r]
    if not obs or not cmd:
        raise DiagnosisError("NO_POLICY_DATA", "need policy observations and commands", tl)
    return {
        "path": path,
        "timeline": tl,
        "metadata": meta,
        "summary": summary,
        "rows": rows,
        "policy": policy,
        "obs": obs,
        "cmd": cmd,
    }


def _mode_times(rows):
    times = defaultdict(float)
    for a, b in zip(rows, rows[1:]):
        dt = (b["mono_ns"] - a["mono_ns"]) / 1e9
        if dt > 0:
            times[a["mode"]] += dt
    return times


def _episode_samples(
    ep,
    *,
    close_mm=18.0,
    open_mm=35.0,
    stall_window_s=1.0,
    stall_threshold_deg=0.5,
    jitter_threshold_deg=0.2,
):
    policy = ep["policy"]
    obs = ep["obs"]
    cmd = ep["cmd"]
    start = min(r["mono_ns"] for r in policy)
    end = max(r["mono_ns"] for r in policy)
    duration = (end - start) / 1e9
    s = _empty_samples()
    s.update(
        {
            "duration_s": duration,
            "obs_count": len(obs),
            "cmd_count": len(cmd),
            "grip_close_mm": float(close_mm),
            "grip_open_mm": float(open_mm),
        }
    )
    mt = _mode_times(ep["rows"])
    s["policy_time_s"] = mt.get("policy", 0.0)
    s["human_time_s"] = mt.get("human", 0.0)
    s["idle_time_s"] = mt.get("idle", 0.0)
    s["policy_rows"] = sum(1 for r in ep["rows"] if r["mode"] == "policy")
    s["human_rows"] = sum(1 for r in ep["rows"] if r["mode"] == "human")
    cmd_t = np.asarray([r["mono_ns"] for r in cmd], dtype=np.float64)
    raw = np.stack([r["raw_goal"] for r in cmd])
    pos = np.stack([r["position"] for r in cmd])
    segs = [r.get("segment") for r in cmd]
    same_seg = np.ones(max(0, len(cmd) - 1), dtype=bool)
    for i in range(1, len(cmd)):
        if segs[i] is not None and segs[i - 1] is not None and segs[i] != segs[i - 1]:
            same_seg[i - 1] = False
    raw_steps_all, raw_speeds_all = _steps_and_speeds(raw, cmd_t)
    pos_steps_all, pos_speeds_all = _steps_and_speeds(pos, cmd_t)
    s["raw_steps_deg"] = raw_steps_all[same_seg] if len(same_seg) else raw_steps_all
    s["raw_speeds_deg_s"] = raw_speeds_all[same_seg] if len(same_seg) else raw_speeds_all
    s["pos_steps_deg"] = pos_steps_all[same_seg] if len(same_seg) else pos_steps_all
    s["pos_speeds_deg_s"] = pos_speeds_all[same_seg] if len(same_seg) else pos_speeds_all
    raw_d = np.diff(raw[:, :7], axis=0) * RAD2DEG
    pos_d = np.diff(pos[:, :7], axis=0) * RAD2DEG
    if len(same_seg):
        raw_d = raw_d[same_seg]
        pos_d = pos_d[same_seg]
    s["raw_jitter_count"], s["raw_jitter_denom"] = _jitter_counts(raw_d, jitter_threshold_deg)
    s["pos_jitter_count"], s["pos_jitter_denom"] = _jitter_counts(pos_d, jitter_threshold_deg)
    # chunk boundaries (supports policy_chunk as dict with chunk_id/id, int, or str)
    cids = []
    for r in cmd:
        pc = r.get("policy_chunk")
        if isinstance(pc, dict):
            cid = pc.get("chunk_id", pc.get("id"))
        elif isinstance(pc, (int, str, float)) and not isinstance(pc, bool):
            cid = pc
        else:
            cid = None
        cids.append(cid)
    segs = [r.get("segment") for r in cmd]
    jumps = []
    if any(c is not None for c in cids):
        detection = "policy_chunk"
        chunk_steps = None
        for i in range(1, len(cmd)):
            if segs[i] is not None and segs[i - 1] is not None and segs[i] != segs[i - 1]:
                continue
            if cids[i] is not None and cids[i] != cids[i - 1]:
                jumps.append(float(np.max(np.abs(raw[i, :7] - raw[i - 1, :7]))) * RAD2DEG)
    else:
        cs = ep["metadata"].get("n_action_steps")
        if not isinstance(cs, int) or isinstance(cs, bool) or cs <= 0:
            cs = ep["metadata"].get("chunk_steps")
        if isinstance(cs, int) and not isinstance(cs, bool) and cs > 0:
            detection, chunk_steps = "metadata_chunk_steps", int(cs)
        else:
            detection, chunk_steps = "default_chunk_steps", DEFAULT_CHUNK
        for i in range(chunk_steps, len(cmd), chunk_steps):
            jumps.append(float(np.max(np.abs(raw[i, :7] - raw[i - 1, :7]))) * RAD2DEG)
    s["chunk_jumps_deg"] = np.asarray(jumps, dtype=np.float64)
    s["boundary_detection"] = detection
    s["chunk_steps"] = chunk_steps
    # stall windows (fully inside policy span)
    ot = np.asarray([r["mono_ns"] for r in obs], dtype=np.float64)
    om = np.stack([r["measured"] for r in obs])[:, :7] * RAD2DEG
    intervals = []
    window_ns = int(round(stall_window_s * 1e9))
    if duration > 0 and len(obs) >= 2:
        for i, t in enumerate(ot):
            if t + window_ns > end:
                break
            sel = om[(ot >= t) & (ot <= t + window_ns)]
            if len(sel) < 2:
                continue
            if float(np.max(np.max(sel, axis=0) - np.min(sel, axis=0))) < stall_threshold_deg:
                intervals.append((t, t + window_ns))
    if intervals:
        intervals.sort()
        merged = [list(intervals[0])]
        for a, b in intervals[1:]:
            if a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        s["stall_duration_s"] = sum((b - a) / 1e9 for a, b in merged)
        s["stall_windows"] = len(intervals)
    # tracking against last_command or latest command <= obs time
    diffs = []
    grip_diffs = []
    last_cmd = 0
    nearest = 0
    unaligned = 0
    cmd_by_idx = {r["index"]: r["position"] for r in cmd if "index" in r}
    for r in obs:
        ref = r.get("last_command")
        if ref is not None:
            cvec = ref
            last_cmd += 1
        elif "last_command_index" in r and r["last_command_index"] in cmd_by_idx:
            cvec = cmd_by_idx[r["last_command_index"]]
            last_cmd += 1
        else:
            idx = bisect.bisect_right(cmd_t, r["mono_ns"]) - 1
            if idx < 0:
                unaligned += 1
                continue
            cvec = pos[idx]
            nearest += 1
        diffs.append(np.abs(cvec[:7] - r["measured"][:7]) * RAD2DEG)
        grip_diffs.append(abs(float(cvec[7] - r["measured"][7])) * 1000.0)
    s["tracking_diffs_deg"] = np.asarray(diffs) if diffs else np.zeros((0, 7))
    s["grip_diffs_mm"] = np.asarray(grip_diffs)
    s["tracking_last_command"] = last_cmd
    s["tracking_nearest"] = nearest
    s["tracking_unaligned"] = unaligned
    # gripper
    gm = np.asarray([r["measured"][7] for r in obs], dtype=np.float64) * 1000.0
    gr = np.asarray([r["raw_goal"][7] for r in cmd], dtype=np.float64) * 1000.0
    s["grip_measured_mm"] = gm
    s["grip_raw_mm"] = gr
    s["grip_raw_deltas_mm"] = np.abs(np.diff(gr)) if len(gr) >= 2 else np.zeros(0)
    state = None
    transitions = 0
    first_close = None
    for r, g in zip(obs, gm):
        if state != "closed" and g < close_mm:
            if state == "open":
                transitions += 1
            state = "closed"
            if first_close is None:
                first_close = r["mono_ns"]
        elif state != "open" and g > open_mm:
            if state == "closed":
                transitions += 1
            state = "open"
    s["grip_transitions"] = transitions
    s["grip_first_close_fracs"] = [
        ((first_close - start) / 1e9 / duration)
        if (first_close is not None and duration > 0)
        else None
    ]
    final_min = None
    if len(obs):
        tail = [r for r in obs if r["mono_ns"] >= end - 2_000_000_000]
        sel = tail if tail else [obs[-1]]
        final_min = min(float(r["measured"][7]) * 1000.0 for r in sel)
    s["grip_final_2s_not_released"] = [bool(final_min is not None and final_min < 20.0)]
    s["grip_final_2s_min_mms"] = [float(final_min)] if final_min is not None else []
    return s


def discover_episodes(root):
    root = Path(root)
    if not root.exists():
        raise DiagnosisError("RUN_PATH_MISSING", "run path does not exist", root)
    found = []
    if root.name.startswith("episode_") and (root / "timeline.jsonl").is_file():
        found.append(root)
    else:
        for p in root.rglob("episode_*"):
            if p.is_dir() and (p / "timeline.jsonl").is_file():
                found.append(p)
        if not found and (root / "timeline.jsonl").is_file():
            found.append(root)
    uniq = sorted({p.resolve() for p in found})
    if not uniq:
        raise DiagnosisError("NO_EPISODES", "no episode_* with timeline.jsonl", root)
    return [Path(p) for p in uniq]


def _run_report(
    label, root, close_mm, open_mm, stall_window_s, stall_threshold_deg, jitter_threshold_deg
):
    eps = discover_episodes(root)
    episodes = []
    samples = []
    for ep_path in eps:
        ep = load_episode(ep_path)
        s = _episode_samples(
            ep,
            close_mm=close_mm,
            open_mm=open_mm,
            stall_window_s=stall_window_s,
            stall_threshold_deg=stall_threshold_deg,
            jitter_threshold_deg=jitter_threshold_deg,
        )
        metrics = _metrics_from_samples(s)
        metrics["episode_count"] = 1
        try:
            rel = str(ep_path.relative_to(Path(root)))
        except ValueError:
            rel = ep_path.name
        episodes.append({"episode": rel, "metrics": metrics})
        samples.append(s)
    merged = _merge_samples(samples)
    summary = _metrics_from_samples(merged)
    summary["episode_count"] = len(eps)
    return {
        "label": label,
        "path": str(Path(root).resolve()),
        "episode_count": len(eps),
        "episodes": episodes,
        "summary": summary,
    }


def _flatten_run(metrics):
    raw = metrics["raw_goal_max"]
    pos = metrics["position_max"]
    chunk = metrics["chunk_boundary"]["jump_deg"]
    tr = metrics["tracking"]
    grip = metrics["gripper"]
    return {
        "duration_s": metrics["duration_s"],
        "obs_count": metrics["obs_count"],
        "cmd_count": metrics["cmd_count"],
        "policy_ratio": metrics["policy_ratio"],
        "human_ratio": metrics["human_ratio"],
        "raw_step_rms": raw["step_rms_deg"],
        "raw_step_p95": raw["step_p95_deg"],
        "raw_step_max": raw["step_max_deg"],
        "raw_speed_rms": raw["speed_rms_deg_s"],
        "raw_speed_p95": raw["speed_p95_deg_s"],
        "raw_speed_max": raw["speed_max_deg_s"],
        "raw_jitter": raw["jitter_rate"],
        "pos_step_rms": pos["step_rms_deg"],
        "pos_step_p95": pos["step_p95_deg"],
        "pos_step_max": pos["step_max_deg"],
        "pos_speed_rms": pos["speed_rms_deg_s"],
        "pos_speed_p95": pos["speed_p95_deg_s"],
        "pos_speed_max": pos["speed_max_deg_s"],
        "pos_jitter": pos["jitter_rate"],
        "chunk_median": chunk["median"],
        "chunk_p95": chunk["p95"],
        "chunk_max": chunk["max"],
        "chunk_count": chunk["n"],
        "chunk_detection": metrics["chunk_boundary"]["detection"],
        "stall_ratio": metrics["stall_ratio"],
        "tracking_median": max([x for x in tr["median_deg"] if x is not None], default=None),
        "tracking_p95": max([x for x in tr["p95_deg"] if x is not None], default=None),
        "grip_diff_median": tr["grip_diff_mm"]["median"],
        "grip_diff_p95": tr["grip_diff_mm"]["p95"],
        "grip_min": grip["measured_min_mm"],
        "grip_max": grip["measured_max_mm"],
        "grip_transitions": grip["transitions"],
        "first_close_fraction": grip["first_close_fraction"],
        "final_2s_min_grip": grip["final_2s_min_grip_mm"],
        "final_2s_not_released": grip["final_2s_not_released"],
        "grip_jitter_p95": grip["raw_goal_jitter_p95_mm"],
    }


def _fmt(v):
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def build_markdown(report):
    runs = report["runs"]
    flats = [_flatten_run(r["summary"]) for r in runs]
    lines = [
        "# Recap rollout gap diagnostics",
        "",
        "> diagnostic_only=true, hardware_verified=false. "
        "Kinematic diagnostics only; does not replace human video success judgement.",
        "",
    ]
    lines += ["## Run summary", ""]
    cols = [
        "run",
        "episodes",
        "duration_s",
        "obs",
        "cmd",
        "policy_ratio",
        "human_ratio",
        "raw_speed_rms",
        "raw_speed_p95",
        "raw_speed_max",
        "raw_jitter",
        "pos_speed_max",
        "chunk_median",
        "chunk_p95",
        "chunk_max",
        "stall_ratio",
        "tracking_median",
        "tracking_p95",
        "grip_min",
        "grip_max",
        "grip_transitions",
        "first_close",
        "final_2s_min_grip",
        "final_2s_grip",
        "grip_jitter_p95",
    ]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    for r, f in zip(runs, flats):
        vals = [
            r["label"],
            r["episode_count"],
            f["duration_s"],
            f["obs_count"],
            f["cmd_count"],
            f["policy_ratio"],
            f["human_ratio"],
            f["raw_speed_rms"],
            f["raw_speed_p95"],
            f["raw_speed_max"],
            f["raw_jitter"],
            f["pos_speed_max"],
            f["chunk_median"],
            f["chunk_p95"],
            f["chunk_max"],
            f["stall_ratio"],
            f["tracking_median"],
            f["tracking_p95"],
            f["grip_min"],
            f["grip_max"],
            f["grip_transitions"],
            f["first_close_fraction"],
            f["final_2s_min_grip"],
            f["final_2s_not_released"],
            f["grip_jitter_p95"],
        ]
        lines.append("| " + " | ".join(_fmt(v) for v in vals) + " |")
    if len(runs) > 1:
        lines += ["", "## Delta vs first baseline", ""]
        keys = list(flats[0].keys())
        lines.append(
            "| metric | baseline | " + " | ".join(f"{r['label']} (delta)" for r in runs[1:]) + " |"
        )
        lines.append("|" + "|".join(["---"] * (2 + len(runs) - 1)) + "|")
        for key in keys:
            base = flats[0][key]
            row = [key, _fmt(base)]
            for f in flats[1:]:
                cur = f[key]
                delta = (
                    (cur - base)
                    if isinstance(base, (int, float))
                    and isinstance(cur, (int, float))
                    and not isinstance(base, bool)
                    and not isinstance(cur, bool)
                    else None
                )
                row.append(f"{_fmt(cur)} ({_fmt(delta)})")
            lines.append("| " + " | ".join(row) + " |")
    lines += ["", "## Episodes", ""]
    cols2 = [
        "run",
        "episode",
        "duration_s",
        "obs",
        "cmd",
        "policy_ratio",
        "human_ratio",
        "raw_speed_max",
        "raw_jitter",
        "chunk_median",
        "chunk_p95",
        "chunk_max",
        "stall_ratio",
        "tracking_p95",
        "grip_min",
        "grip_max",
        "transitions",
        "first_close",
        "final_2s_min",
        "final_2s",
    ]
    lines.append("| " + " | ".join(cols2) + " |")
    lines.append("|" + "|".join(["---"] * len(cols2)) + "|")
    for r in runs:
        for e in r["episodes"]:
            m = e["metrics"]
            f = _flatten_run(m)
            vals = [
                r["label"],
                e["episode"],
                m["duration_s"],
                m["obs_count"],
                m["cmd_count"],
                m["policy_ratio"],
                m["human_ratio"],
                f["raw_speed_max"],
                f["raw_jitter"],
                f["chunk_median"],
                f["chunk_p95"],
                f["chunk_max"],
                m["stall_ratio"],
                f["tracking_p95"],
                f["grip_min"],
                f["grip_max"],
                f["grip_transitions"],
                f["first_close_fraction"],
                f["final_2s_min_grip"],
                f["final_2s_not_released"],
            ]
            lines.append("| " + " | ".join(_fmt(v) for v in vals) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--run", action="append", required=True, help="label=PATH (repeatable; first is baseline)"
    )
    ap.add_argument("--output-json")
    ap.add_argument("--output-md")
    ap.add_argument("--close-mm", type=float, default=18.0)
    ap.add_argument("--open-mm", type=float, default=35.0)
    ap.add_argument("--stall-window-s", type=float, default=1.0)
    ap.add_argument("--stall-threshold-deg", type=float, default=0.5)
    ap.add_argument("--jitter-threshold-deg", type=float, default=0.2)
    args = ap.parse_args(argv)
    try:
        if not (0 <= args.close_mm < args.open_mm):
            raise DiagnosisError("BAD_GRIP_THRESHOLDS", "require 0 <= close_mm < open_mm")
        specs = []
        labels = set()
        for spec in args.run:
            if "=" not in spec:
                raise DiagnosisError("BAD_RUN_SPEC", f"expected label=PATH, got {spec!r}")
            label, path = spec.split("=", 1)
            label = label.strip()
            if not label or label in labels:
                raise DiagnosisError("BAD_RUN_SPEC", f"empty/duplicate run label {label!r}")
            labels.add(label)
            specs.append((label, path))
        runs = [
            _run_report(
                label,
                path,
                args.close_mm,
                args.open_mm,
                args.stall_window_s,
                args.stall_threshold_deg,
                args.jitter_threshold_deg,
            )
            for label, path in specs
        ]
        report = {
            "format": 1,
            "diagnostic_only": True,
            "hardware_verified": False,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "runs": runs,
            "comparisons": [],
        }
        base = _flatten_run(runs[0]["summary"]) if runs else {}
        for r in runs[1:]:
            cur = _flatten_run(r["summary"])
            delta = {
                k: (cur[k] - base[k])
                for k in base
                if isinstance(base.get(k), (int, float))
                and isinstance(cur.get(k), (int, float))
                and not isinstance(base.get(k), bool)
                and not isinstance(cur.get(k), bool)
            }
            report["comparisons"].append(
                {"run": r["label"], "baseline": runs[0]["label"], "delta": delta}
            )
        if args.output_json:
            p = Path(args.output_json)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if args.output_md:
            p = Path(args.output_md)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(build_markdown(report), encoding="utf-8")
        if not args.output_json and not args.output_md:
            print(json.dumps(report, indent=2), flush=True)
        return 0
    except (DiagnosisError, ValueError, OSError) as exc:
        print(f"error: {exc}", flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
