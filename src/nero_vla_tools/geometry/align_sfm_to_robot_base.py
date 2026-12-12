"""Offline SfM -> robot-base alignment helpers.

Pure CPU: standard library + numpy + scipy.  No camera, robot, server or GPU.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

try:  # script and module use
    from .transform_gaussian_ply import (
        compose_sim3,
        invert_sim3,
        transform_camera_poses_sim3,
        validate_proper_sim3,
    )
except ImportError:  # pragma: no cover - direct script import
    from transform_gaussian_ply import (
        compose_sim3,
        invert_sim3,
        transform_camera_poses_sim3,
        validate_proper_sim3,
    )


class TriangulationError(ValueError):
    def __init__(self, code, message, diagnostics=None):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.diagnostics = diagnostics or {}


class Sim3FitError(ValueError):
    def __init__(self, code, message, diagnostics=None):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.diagnostics = diagnostics or {}


def _as_points(name, pts):
    a = np.asarray(pts, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 3:
        raise ValueError(f"{name} must be (N,3)")
    if not np.isfinite(a).all():
        raise Sim3FitError("NONFINITE", f"{name} contains NaN/Inf")
    return a


def _dist_vec(dist):
    if dist is None:
        return np.zeros(5)
    d = np.asarray(dist, dtype=np.float64).reshape(-1)
    if d.size == 4:
        d = np.concatenate([d, [0.0]])
    if d.size != 5 or not np.isfinite(d).all():
        raise ValueError("dist must be 4 or 5 finite coefficients")
    return d


def _distort_normalized(x, y, dist):
    k1, k2, p1, p2, k3 = dist
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return xd, yd


def undistort_normalized(xd, yd, dist):
    """Invert the OpenCV 5-parameter distortion (pure numpy fixed point)."""
    dist = _dist_vec(dist)
    if not np.any(dist):
        return np.asarray(xd, dtype=np.float64), np.asarray(yd, dtype=np.float64)
    xd = np.asarray(xd, dtype=np.float64)
    yd = np.asarray(yd, dtype=np.float64)
    x = xd.copy()
    y = yd.copy()
    for _ in range(80):
        k1, k2, p1, p2, k3 = dist
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        xn = (xd - dx) / radial
        yn = (yd - dy) / radial
        if max(float(np.max(np.abs(xn - x))), float(np.max(np.abs(yn - y)))) < 1e-14:
            x, y = xn, yn
            break
        x, y = xn, yn
    return x, y


def _intrinsics(K):
    K = np.asarray(K, dtype=np.float64)
    if K.shape != (3, 3) or not np.isfinite(K).all():
        raise ValueError("intrinsics must be finite 3x3")
    return K


def _c2w(pose):
    P = np.asarray(pose, dtype=np.float64)
    if P.shape not in ((4, 4), (3, 4)):
        raise ValueError("camera pose must be 4x4 or 3x4")
    R = P[:3, :3]
    t = P[:3, 3]
    if np.max(np.abs(R.T @ R - np.eye(3))) > 1e-5 or np.linalg.det(R) <= 0:
        raise ValueError("camera rotation is not proper")
    return R, t


def project_world_points(points, c2w, intrinsics, dist=None):
    """Project world points through a c2w camera; returns (N,2) and depth (N,)."""
    X = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    R, tc = _c2w(c2w)
    K = _intrinsics(intrinsics)
    d = _dist_vec(dist)
    t_wc = -R.T @ tc
    p = X @ R + t_wc  # R^T (X - t_center)
    z = p[:, 2]
    if np.any(z <= 0) or not np.isfinite(p).all():
        raise ValueError("point is behind/non-finite in camera")
    x = p[:, 0] / z
    y = p[:, 1] / z
    xd, yd = _distort_normalized(x, y, d)
    u = K[0, 0] * xd + K[0, 1] * yd + K[0, 2]
    v = K[1, 0] * xd + K[1, 1] * yd + K[1, 2]
    return np.stack([u, v], axis=1), z


def _project_one(X, R_wc, t_wc, K, dist):
    p = R_wc @ X + t_wc
    z = float(p[2])
    if not math.isfinite(z) or z <= 0:
        return None
    x, y = float(p[0] / z), float(p[1] / z)
    xd, yd = _distort_normalized(x, y, dist)
    return np.array([K[0, 0] * xd + K[0, 1] * yd + K[0, 2], K[1, 0] * xd + K[1, 1] * yd + K[1, 2]])


def triangulate_multiview_points(
    observations, poses_c2w, intrinsics_list, dist_list=None, *, min_parallax_deg=5.0
):
    """Triangulate matched 2D points with DLT + nonlinear reprojection.

    Returns ``(points_sfm, diagnostics)``.  ``diagnostics`` includes per-point
    RMS pixel errors and parallax, plus median/P95/max summaries and the
    ``min_parallax_deg`` gate.  A max parallax below the gate raises
    ``TriangulationError('LOW_PARALLAX', ...)``.
    """
    obs = [np.asarray(o, dtype=np.float64) for o in observations]
    if len(obs) < 2:
        raise ValueError("at least two views are required")
    if len(obs) != len(poses_c2w) or len(obs) != len(intrinsics_list):
        raise ValueError("observations/poses/intrinsics length mismatch")
    m = len(obs[0])
    if m < 1 or any(o.shape != (m, 2) for o in obs):
        raise ValueError("observations must all be (M,2) with the same M")
    if not all(np.isfinite(o).all() for o in obs):
        raise ValueError("observations contain NaN/Inf")
    poses = [_c2w(p) for p in poses_c2w]
    Ks = [_intrinsics(K) for K in intrinsics_list]
    if dist_list is None:
        dists = [np.zeros(5) for _ in obs]
    else:
        if len(dist_list) != len(obs):
            raise ValueError("dist_list length mismatch")
        dists = [_dist_vec(d) for d in dist_list]
    Pnorm = []
    for (R, t), K, d in zip(poses, Ks, dists):
        R_wc = R.T
        t_wc = -R_wc @ t
        Pnorm.append(np.hstack([R_wc, t_wc.reshape(3, 1)]))
    # Normalized undistorted observations for the linear DLT.
    norm_obs = []
    for o, K, d in zip(obs, Ks, dists):
        Kinv = np.linalg.inv(K)
        h = np.hstack([o, np.ones((m, 1))])
        q = h @ Kinv.T
        xd = q[:, 0] / q[:, 2]
        yd = q[:, 1] / q[:, 2]
        x, y = undistort_normalized(xd, yd, d)
        norm_obs.append(np.stack([x, y], axis=1))
    points = np.zeros((m, 3), dtype=np.float64)
    per_err = np.zeros(m, dtype=np.float64)
    per_parallax = np.zeros(m, dtype=np.float64)
    centers = np.array([R @ np.zeros(3) + t for (R, t) in poses])  # c2w centers
    for j in range(m):
        A = np.zeros((2 * len(obs), 4), dtype=np.float64)
        for i, (xy, P) in enumerate(zip(norm_obs, Pnorm)):
            x, y = xy[j]
            A[2 * i] = x * P[2] - P[0]
            A[2 * i + 1] = y * P[2] - P[1]
        _, _, Vt = np.linalg.svd(A)
        Xh = Vt[-1]
        if abs(Xh[3]) < 1e-12:
            raise TriangulationError(
                "POINT_AT_INFINITY", f"point {j} has near-zero homogeneous weight"
            )
        X0 = Xh[:3] / Xh[3]

        def residual(X):
            res = []
            for (R, t), K, d, o in zip(poses, Ks, dists, obs):
                R_wc, t_wc = R.T, -R.T @ t
                uv = _project_one(X, R_wc, t_wc, K, d)
                if uv is None:
                    res.extend([1e6, 1e6])
                else:
                    res.extend([uv[0] - o[j, 0], uv[1] - o[j, 1]])
            return np.asarray(res, dtype=np.float64)

        try:
            sol = least_squares(
                residual, X0, method="lm", max_nfev=400, xtol=1e-14, ftol=1e-14, gtol=1e-14
            )
            X = sol.x if np.isfinite(sol.x).all() else X0
        except Exception:
            X = X0
        points[j] = X
        r = residual(X)
        per_err[j] = float(np.sqrt(np.mean(r * r)))
        rays = []
        for R, t in poses:
            c = t
            v = X - c
            n = np.linalg.norm(v)
            if n > 0:
                rays.append(v / n)
        if len(rays) >= 2:
            Rm = np.asarray(rays)
            cos = np.clip(Rm @ Rm.T, -1.0, 1.0)
            per_parallax[j] = float(np.degrees(np.max(np.arccos(cos))))
        else:
            per_parallax[j] = 0.0

    def summary(a):
        return {
            "median": float(np.median(a)),
            "p95": float(np.percentile(a, 95)),
            "max": float(np.max(a)),
        }

    diag = {
        "num_views": len(obs),
        "num_points": m,
        "reprojection_error_px": {
            **summary(per_err),
            "per_point": per_err.tolist(),
        },
        "parallax_deg": {
            "max": float(np.max(per_parallax)),
            "median": float(np.median(per_parallax)),
            "per_point": per_parallax.tolist(),
        },
        "min_parallax_deg": None if min_parallax_deg is None else float(min_parallax_deg),
        "distortion_used": bool(any(np.any(d) for d in dists)),
    }
    if min_parallax_deg is not None and float(np.max(per_parallax)) < float(min_parallax_deg):
        raise TriangulationError(
            "LOW_PARALLAX",
            f"max parallax {np.max(per_parallax):.3f} deg < {min_parallax_deg} deg",
            diag,
        )
    return points, diag


def _rms(pred, dst):
    return float(np.sqrt(np.mean(np.sum((pred - dst) ** 2, axis=1))))


def fit_proper_sim3_umeyama(src_pts, dst_pts, min_rank2_ratio=1e-2, reflection_ratio_gate=2.0):
    """Fit dst = s R src + t with proper R (det=+1) and s>0.

    Planar (rank-2) point sets are accepted; collinear/near-collinear source
    sets raise ``Sim3FitError('COLLINEAR_DEGENERATE')``.  A mirror/reflection
    correspondence raises ``Sim3FitError('REFLECTION_DETECTED')``.
    """
    src = _as_points("src_pts", src_pts)
    dst = _as_points("dst_pts", dst_pts)
    if len(src) < 3 or len(dst) < 3 or len(src) != len(dst):
        raise Sim3FitError(
            "INSUFFICIENT_POINTS", "at least three matched finite points are required"
        )
    sm = src.mean(axis=0)
    dm = dst.mean(axis=0)
    sc = src - sm
    dc = dst - dm
    sv = np.linalg.svd(sc, compute_uv=False)
    s1 = float(sv[0]) if len(sv) else 0.0
    if s1 <= 0:
        raise Sim3FitError("COLLINEAR_DEGENERATE", "source points have zero extent")
    s2 = float(sv[1]) if len(sv) > 1 else 0.0
    if s2 / s1 < float(min_rank2_ratio):
        raise Sim3FitError(
            "COLLINEAR_DEGENERATE",
            f"sigma2/sigma1={s2 / s1:.3e} < {min_rank2_ratio}",
            {"sigma": sv.tolist()},
        )
    var = float(np.mean(np.sum(sc * sc, axis=1)))
    if var <= 0:
        raise Sim3FitError("COLLINEAR_DEGENERATE", "zero source variance")
    C = (dc.T @ sc) / len(src)
    U, D, Vt = np.linalg.svd(C)
    UVt = U @ Vt
    det_free = float(np.linalg.det(UVt))
    # Free orthogonal Procrustes (may be a reflection).
    R_free = UVt
    s_free = float(np.sum(D)) / var
    t_free = dm - s_free * (R_free @ sm)
    free_rms = _rms(s_free * (src @ R_free.T) + t_free, dst)
    # Proper Sim(3).
    S = np.diag([1.0, 1.0, np.sign(det_free) if abs(det_free) > 1e-15 else 1.0])
    R = U @ S @ Vt
    s = float(np.sum(D * np.diag(S))) / var
    t = dm - s * (R @ sm)
    proper_rms = _rms(s * (src @ R.T) + t, dst)
    if det_free < 0 and proper_rms > max(1e-4, float(reflection_ratio_gate) * max(free_rms, 1e-12)):
        raise Sim3FitError(
            "REFLECTION_DETECTED",
            f"free solution is a reflection (rms={free_rms:.3e}); proper rms={proper_rms:.3e}",
            {
                "free_rms": free_rms,
                "proper_rms": proper_rms,
                "sigma": sv.tolist(),
                "det_free": det_free,
            },
        )
    R, t, s = validate_proper_sim3(R, t, s)
    return R, t, s


def _pose_rot_t(P):
    P = np.asarray(P, dtype=np.float64)
    if P.shape not in ((4, 4), (3, 4)):
        raise ValueError("pose must be 4x4 or 3x4")
    return P[:3, :3], P[:3, 3]


def _rot_angle_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def cross_check_with_pnp_trajectory(
    sfm_c2w_list,
    pnp_T_cam_board_list,
    T_base_board,
    R,
    t,
    s,
    max_pos_err_mm=10.0,
    max_rot_err_deg=2.0,
):
    """Cross-check Sim(3)-transformed SfM cameras against PnP board poses."""
    R, t, s = validate_proper_sim3(R, t, s)
    if len(sfm_c2w_list) != len(pnp_T_cam_board_list):
        raise ValueError("SfM and PnP trajectory lengths differ")
    T_base_board = np.asarray(T_base_board, dtype=np.float64)
    if T_base_board.shape != (4, 4):
        raise ValueError("T_base_board must be 4x4")
    sim3 = transform_camera_poses_sim3(sfm_c2w_list, R, t, s)
    pos, rot = [], []
    for i, (cs, cb) in enumerate(zip(sim3, pnp_T_cam_board_list)):
        T_cb = np.asarray(cb, dtype=np.float64)
        if T_cb.shape != (4, 4):
            raise ValueError("pnp_T_cam_board must be 4x4")
        T_pnp = T_base_board @ np.linalg.inv(T_cb)
        Rp, tp = _pose_rot_t(T_pnp)
        Rs, ts = _pose_rot_t(cs)
        pos.append(float(np.linalg.norm(tp - ts)) * 1000.0)
        rot.append(_rot_angle_deg(Rp, Rs))
    pos = np.asarray(pos)
    rot = np.asarray(rot)

    def summary(a):
        return {
            "median": float(np.median(a)) if len(a) else None,
            "p95": float(np.percentile(a, 95)) if len(a) else None,
            "max": float(np.max(a)) if len(a) else None,
        }

    passed = bool(
        len(pos) > 0
        and float(np.max(pos)) <= float(max_pos_err_mm)
        and float(np.max(rot)) <= float(max_rot_err_deg)
    )
    return {
        "passed": passed,
        "frames": len(pos),
        "pos_err_mm": {**summary(pos), "per_frame": pos.tolist()},
        "rot_err_deg": {**summary(rot), "per_frame": rot.tolist()},
        "thresholds": {
            "max_pos_err_mm": float(max_pos_err_mm),
            "max_rot_err_deg": float(max_rot_err_deg),
        },
    }


def evaluate_off_plane_checkpoints(src_offplane, dst_offplane, R, t, s, max_err_mm=5.0):
    """Independent off-plane check; empty/None must remain explicitly unverified."""
    R, t, s = validate_proper_sim3(R, t, s)
    if src_offplane is None or dst_offplane is None:
        return {
            "off_plane_verified": False,
            "status": "PLANAR_ONLY_UNVERIFIED_NORMAL",
            "hardware_verified": False,
            "num_points": 0,
            "errors_mm": None,
        }
    src = np.asarray(src_offplane, dtype=np.float64)
    dst = np.asarray(dst_offplane, dtype=np.float64)
    if src.size == 0 or dst.size == 0:
        return {
            "off_plane_verified": False,
            "status": "PLANAR_ONLY_UNVERIFIED_NORMAL",
            "hardware_verified": False,
            "num_points": 0,
            "errors_mm": None,
        }
    if src.ndim != 2 or src.shape[1] != 3 or dst.shape != src.shape:
        raise ValueError("off-plane checkpoints must be matching (N,3)")
    if len(src) < 1 or not np.isfinite(src).all() or not np.isfinite(dst).all():
        raise ValueError("off-plane checkpoints must be finite")
    pred = s * (src @ R.T) + t
    err = np.linalg.norm(pred - dst, axis=1) * 1000.0
    passed = bool(np.max(err) <= float(max_err_mm))
    return {
        "off_plane_verified": passed,
        "status": "VERIFIED" if passed else "FAILED",
        "hardware_verified": False,
        "num_points": len(src),
        "max_err_mm": float(np.max(err)),
        "median_err_mm": float(np.median(err)),
        "max_threshold_mm": float(max_err_mm),
        "errors_mm": err.tolist(),
    }


def compose_sfm_nerfstudio_to_base(
    T_sfm_to_ns_3x4, ns_scale, R_sfm_to_base, t_sfm_to_base, s_sfm_to_base
):
    """Compose p_ns = ns_scale*(R_ns p_sfm + t_ns) with SfM->Base Sim(3)."""
    T = np.asarray(T_sfm_to_ns_3x4, dtype=np.float64)
    if T.shape != (3, 4):
        raise ValueError("T_sfm_to_ns_3x4 must be 3x4")
    R_ns = T[:, :3]
    t_ns = T[:, 3]
    if np.max(np.abs(R_ns.T @ R_ns - np.eye(3))) > 1e-5 or np.linalg.det(R_ns) <= 0:
        raise ValueError("Nerfstudio dataparser rotation must be proper")
    ns_scale = float(ns_scale)
    if not math.isfinite(ns_scale) or ns_scale <= 0:
        raise ValueError("ns_scale must be finite and > 0")
    R, t, s = validate_proper_sim3(R_sfm_to_base, t_sfm_to_base, s_sfm_to_base)
    R_out = R @ R_ns.T
    t_out = t - s * (R @ (R_ns.T @ t_ns))
    s_out = s / ns_scale
    return validate_proper_sim3(R_out, t_out, s_out)


def build_alignment_report(
    *, triangulation=None, sim3=None, pnp_cross_check=None, off_plane=None, min_parallax_deg=5.0
):
    """JSON-ready report with the required explicit verification flags."""
    off_verified = bool(off_plane.get("off_plane_verified", False)) if off_plane else False
    sim3_json = None
    if sim3 is not None:
        R, t, s = sim3
        sim3_json = {"R": np.asarray(R).tolist(), "t": np.asarray(t).tolist(), "s": float(s)}
    return {
        "hardware_verified": False,
        "off_plane_verified": off_verified,
        "off_plane": off_plane,
        "min_parallax_deg": float(min_parallax_deg),
        "triangulation": triangulation,
        "sim3": sim3_json,
        "pnp_cross_check": pnp_cross_check,
    }


def write_alignment_report(path, report):
    Path(path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path
