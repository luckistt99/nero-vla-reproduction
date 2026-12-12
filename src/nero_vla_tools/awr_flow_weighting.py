"""AWR-Flow sample weighting, empty-grasp tail filtering and weighted losses.

Pure offline NumPy; no text ``Advantage`` token, torch, robot or GPU dependency.
"""

from __future__ import annotations

import math

import numpy as np


class AWRWeightError(ValueError):
    pass


def _as_actions(actions_8d):
    arr = np.asarray(actions_8d, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 8 or arr.shape[0] == 0:
        raise AWRWeightError("actions_8d must be non-empty (N,8)")
    if not np.isfinite(arr).all():
        raise AWRWeightError("actions_8d contains NaN/Inf")
    return arr


def detect_empty_grasp_tail_mask(
    actions_8d,
    episode_ids,
    close_thresh_mm=2.0,
    min_run_frames=15,
    is_success=None,
    filter_all_long_closed=False,
):
    """Mark long closed-gripper runs within an episode (never across episodes).

    actions_8d[:, 7] is in metres; close_thresh_mm is in millimetres.
    This action-based heuristic does not establish a physical empty grasp.

    By default an unknown-success trajectory is treated as a non-SFT/failed
    candidate and its long closed runs are marked.  is_success=True preserves
    successful trajectories unless filter_all_long_closed=True.
    """
    actions = _as_actions(actions_8d)
    n = len(actions)
    ids = list(episode_ids)
    if len(ids) != n:
        raise AWRWeightError("episode_ids length must match actions")
    thresh = float(close_thresh_mm)
    if not math.isfinite(thresh) or thresh < 0:
        raise AWRWeightError("close_thresh_mm must be finite and >= 0")
    if isinstance(min_run_frames, bool) or not isinstance(min_run_frames, (int, np.integer)):
        raise AWRWeightError("min_run_frames must be a positive int")
    if int(min_run_frames) <= 0:
        raise AWRWeightError("min_run_frames must be > 0")
    if not isinstance(filter_all_long_closed, (bool, np.bool_)):
        raise AWRWeightError("filter_all_long_closed must be bool")
    success_by_ep = {}
    if is_success is not None:
        if isinstance(is_success, (bool, np.bool_)):
            for e in ids:
                success_by_ep[str(e)] = bool(is_success)
        elif isinstance(is_success, dict):
            for e, val in is_success.items():
                if not isinstance(val, (bool, np.bool_)):
                    raise AWRWeightError("is_success dict values must be bool")
                success_by_ep[str(e)] = bool(val)
        else:
            arr = np.asarray(is_success)
            if arr.ndim == 1 and len(arr) == n:
                if arr.dtype != bool:
                    raise AWRWeightError("is_success array must be bool")
                for e, val in zip(ids, arr.tolist()):
                    key = str(e)
                    success_by_ep[key] = bool(success_by_ep.get(key, True) and bool(val))
            else:
                raise AWRWeightError("is_success must be bool, dict or bool array length N")
    groups = {}
    for i, e in enumerate(ids):
        groups.setdefault(str(e), []).append(i)
    mask = np.zeros(n, dtype=bool)
    for eid, idxs in groups.items():
        success = success_by_ep.get(eid, None) if success_by_ep else None
        mark_episode = bool(filter_all_long_closed) or success is not True
        if not mark_episode:
            continue
        grip_mm = actions[idxs, 7] * 1000.0
        run_start = None
        for k, closed in enumerate(grip_mm < thresh):
            if closed and run_start is None:
                run_start = k
            if (not closed or k == len(grip_mm) - 1) and run_start is not None:
                run_end = k if not closed else k + 1
                if run_end - run_start >= int(min_run_frames):
                    mask[np.asarray(idxs[run_start:run_end], dtype=int)] = True
                run_start = None
    return mask


def compute_awr_weights(
    advantages,
    sources,
    *,
    mode="exp",
    beta=0.5,
    w_min=0.0,
    w_max=5.0,
    sft_target_share=0.75,
    drop_mask=None,
):
    adv = np.asarray(advantages, dtype=np.float64)
    if adv.ndim != 1 or adv.size == 0:
        raise AWRWeightError("advantages must be non-empty 1D")
    if not np.isfinite(adv).all():
        raise AWRWeightError("advantages contains NaN/Inf")
    src = list(sources)
    if len(src) != len(adv):
        raise AWRWeightError("sources length mismatch")
    src = [str(s).strip().lower() for s in src]
    if any(not s for s in src):
        raise AWRWeightError("sources must be non-empty strings")
    if mode not in ("exp", "filtered_positive"):
        raise AWRWeightError("mode must be exp or filtered_positive")
    if (
        isinstance(beta, bool)
        or not isinstance(beta, (int, float))
        or not math.isfinite(float(beta))
        or beta <= 0
    ):
        raise AWRWeightError("beta must be finite and > 0")
    lo, hi = float(w_min), float(w_max)
    if not math.isfinite(lo) or not math.isfinite(hi) or lo < 0 or hi < lo:
        raise AWRWeightError("require finite 0 <= w_min <= w_max")
    share = float(sft_target_share)
    if not math.isfinite(share) or not (0.0 < share < 1.0):
        raise AWRWeightError("sft_target_share must be in (0,1)")
    n = len(adv)
    if drop_mask is None:
        drop = np.zeros(n, dtype=bool)
    else:
        drop = np.asarray(drop_mask)
        if drop.ndim != 1 or len(drop) != n or drop.dtype != bool:
            raise AWRWeightError("drop_mask must be a bool array length N")
        drop = drop.copy()
    sft = np.asarray([s == "sft" for s in src], dtype=bool)
    rollout = ~sft
    if not sft.any():
        raise AWRWeightError("no SFT samples")
    if not rollout.any():
        raise AWRWeightError("no rollout samples")
    raw = np.ones(n, dtype=np.float64)
    if mode == "exp":
        expo = np.clip(adv[rollout] / float(beta), -700.0, 700.0)
        raw[rollout] = np.clip(np.exp(expo), lo, hi)
    else:
        raw[rollout] = np.where(adv[rollout] > 0.0, 1.0, 0.0)
    raw[drop] = 0.0
    sft_sum = float(raw[sft].sum())
    rollout_sum = float(raw[rollout].sum())
    if sft_sum <= 0:
        raise AWRWeightError("SFT group is all zero after filtering/drop")
    if rollout_sum <= 0:
        raise AWRWeightError("rollout group is all zero after filtering/drop")
    weights = np.zeros(n, dtype=np.float64)
    target_sft = share * n
    target_rollout = (1.0 - share) * n
    weights[sft] = raw[sft] * (target_sft / sft_sum)
    weights[rollout] = raw[rollout] * (target_rollout / rollout_sum)
    total = float(weights.sum())
    nonzero_rollout = int(np.sum(weights[rollout] > 0))
    summary = {
        "mode": mode,
        "beta": float(beta),
        "w_min": lo,
        "w_max": hi,
        "sft_target_share": share,
        "effective_sft_share": float(weights[sft].sum() / total) if total > 0 else 0.0,
        "effective_rollout_share": float(weights[rollout].sum() / total) if total > 0 else 0.0,
        "sft_count": int(sft.sum()),
        "rollout_count": int(rollout.sum()),
        "nonzero_rollout_count": nonzero_rollout,
        "nonzero_rollout_frac": (nonzero_rollout / int(rollout.sum())) if rollout.any() else 0.0,
        "dropped_count": int(drop.sum()),
        "mean_weight": float(weights.mean()),
        "hardware_verified": False,
    }
    return weights, summary


def build_action_dim_weights(arm_weight=1.0, gripper_weight=2.5):
    for name, value in (("arm_weight", arm_weight), ("gripper_weight", gripper_weight)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise AWRWeightError(f"{name} must be numeric")
        if not math.isfinite(float(value)) or float(value) <= 0:
            raise AWRWeightError(f"{name} must be finite and > 0")
    return np.asarray([float(arm_weight)] * 7 + [float(gripper_weight)], dtype=np.float64)


def compute_weighted_flow_and_anchor_loss(
    pred_v, target_v, sample_weights, dim_weights, param_delta_sq_sum=0.0, anchor_lambda=0.0
):
    pred = np.asarray(pred_v, dtype=np.float64)
    target = np.asarray(target_v, dtype=np.float64)
    if pred.shape != target.shape or pred.ndim != 2 or pred.shape[1] != 8 or pred.shape[0] == 0:
        raise AWRWeightError("pred_v/target_v must be non-empty matching (N,8)")
    if not np.isfinite(pred).all() or not np.isfinite(target).all():
        raise AWRWeightError("pred_v/target_v contains NaN/Inf")
    sw = np.asarray(sample_weights, dtype=np.float64)
    if sw.ndim != 1 or len(sw) != len(pred) or not np.isfinite(sw).all() or np.any(sw < 0):
        raise AWRWeightError("sample_weights must be finite nonnegative (N,)")
    dw = np.asarray(dim_weights, dtype=np.float64)
    if dw.shape != (8,) or not np.isfinite(dw).all() or np.any(dw < 0):
        raise AWRWeightError("dim_weights must be finite nonnegative (8,)")
    pds = float(param_delta_sq_sum)
    al = float(anchor_lambda)
    if not math.isfinite(pds) or pds < 0:
        raise AWRWeightError("param_delta_sq_sum must be finite and >= 0")
    if not math.isfinite(al) or al < 0:
        raise AWRWeightError("anchor_lambda must be finite and >= 0")
    err2 = (pred - target) ** 2
    arm_per_sample = np.sum(err2[:, :7] * dw[:7].reshape(1, 7), axis=1) * sw
    grip_per_sample = err2[:, 7] * dw[7] * sw
    arm_loss = float(np.mean(arm_per_sample))
    gripper_loss = float(np.mean(grip_per_sample))
    flow_loss = arm_loss + gripper_loss
    anchor_loss = al * pds
    return {
        "flow_loss": flow_loss,
        "arm_loss": arm_loss,
        "gripper_loss": gripper_loss,
        "anchor_loss": anchor_loss,
        "total_loss": flow_loss + anchor_loss,
    }
