"""Graphdeco/Splatfacto PLY compatibility assets and CPU/optional-GPU checks."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

try:  # script and module use
    from . import transform_gaussian_ply as gs
except ImportError:  # pragma: no cover - direct script import
    import transform_gaussian_ply as gs


class PLYContractError(ValueError):
    def __init__(self, code, message, report=None):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.report = report or {}


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    if n <= 0:
        raise ValueError("zero vector")
    return v / n


def known_asset(multi=False, seed=1234):
    """Known anisotropic rotated ellipsoid(s) with non-identity wxyz quats."""
    rng = np.random.default_rng(seed)
    n = 4 if multi else 1
    axis = _unit([0.3, -0.4, 0.5])
    angle = 0.6
    q0 = np.array([math.cos(angle / 2.0), *(math.sin(angle / 2.0) * axis)], dtype=np.float64)
    q0 /= np.linalg.norm(q0)
    xyz = np.zeros((n, 3), dtype=np.float64)
    scale = np.zeros((n, 3), dtype=np.float64)
    rot = np.zeros((n, 4), dtype=np.float64)
    f_dc = np.zeros((n, 3), dtype=np.float64)
    f_rest = np.zeros((n, 3, 15), dtype=np.float64)
    opacity = np.zeros((n, 1), dtype=np.float64)
    normals = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        xyz[i] = [0.2 * i - 0.1, -0.15 + 0.1 * i, 0.35 + 0.05 * i]
        scale[i] = [-1.1 + 0.05 * i, -0.2 - 0.03 * i, 0.6 + 0.04 * i]
        q = q0.copy()
        if i:
            q[0] += 0.02 * i
            q /= np.linalg.norm(q)
        rot[i] = q
        f_dc[i] = [0.2 + 0.01 * i, -0.1 + 0.02 * i, 0.3 - 0.01 * i]
        f_rest[i] = rng.normal(scale=0.08, size=(3, 15))
        opacity[i, 0] = 0.7 + 0.02 * i
        normals[i] = _unit([0.1 * i, 0.2, 1.0])
    return {
        "count": n,
        "xyz": xyz,
        "normals": normals,
        "f_dc": f_dc,
        "f_rest": f_rest,
        "opacity": opacity,
        "scale": scale,
        "rot": rot,
        "sh_degree": 3,
        "conventions": dict(gs.CONVENTIONS),
    }


def generate_asset(path, *, multi=False, seed=1234):
    data = known_asset(multi=multi, seed=seed)
    receipt = gs.write_gaussian_ply(path, data)
    return {
        "hardware_verified": False,
        "asset": {
            "path": str(path),
            "count": data["count"],
            "sh_degree": data["sh_degree"],
            "log_scale": np.asarray(data["scale"]).tolist(),
            "quat_wxyz": np.asarray(data["rot"]).tolist(),
            "opacity_logit": np.asarray(data["opacity"]).reshape(-1).tolist(),
            "conventions": dict(gs.CONVENTIONS),
        },
        "write_receipt": receipt,
    }


def _max_abs(a, b):
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def verify_graphdeco_ply_contract(
    ply_path,
    *,
    sim3_seed=2026,
    n_dirs=200,
    require_anisotropic=True,
    require_unit_quat=True,
    min_eigval=1e-9,
):
    """Strict Graphdeco contract + Sim(3) roundtrip + SH invariance.

    For real Splatfacto exports (`ns-export gaussian-splat`), raw quaternions
    are unnormalized (normalized at rasterization) and flat surface splats can
    have valid tiny axes (`exp(2*log_scale) < 1e-9`). Pass
    ``require_anisotropic=False, require_unit_quat=False, min_eigval=0.0``
    (or CLI ``--real-export``) to validate those exports without weakening
    finite/non-zero/Sim(3)/SH checks.
    """
    report = {"valid": False, "hardware_verified": False, "ply_path": str(ply_path), "checks": []}
    try:
        data = gs.read_gaussian_ply(ply_path)
    except Exception as exc:
        raise PLYContractError("PLY_READ_FAILED", str(exc), report) from exc
    errors = []
    # Property order/type is enforced by read_gaussian_ply; assert the expected set.
    has_normals = data["normals"] is not None
    rest_count = 3 * gs.SH_COUNTS[data["sh_degree"]]
    expected = (
        ["x", "y", "z"]
        + (["nx", "ny", "nz"] if has_normals else [])
        + ["f_dc_0", "f_dc_1", "f_dc_2"]
        + [f"f_rest_{i}" for i in range(rest_count)]
        + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    )
    if data["properties"] != expected:
        errors.append("property order/name mismatch")
    # opacity logit -> sigmoid in (0,1)
    op = np.asarray(data["opacity"], dtype=np.float64).reshape(-1)
    sig = 1.0 / (1.0 + np.exp(-np.clip(op, -700.0, 700.0)))
    if not np.all((sig > 0.0) & (sig < 1.0)):
        errors.append("opacity logit sigmoid not in (0,1)")
    # log-scale finite and anisotropic
    sc = np.asarray(data["scale"], dtype=np.float64)
    if not np.isfinite(sc).all():
        errors.append("log_scale contains NaN/Inf")
    if require_anisotropic:
        anis = np.max(sc, axis=1) - np.min(sc, axis=1)
        if np.any(anis <= 1e-3):
            errors.append("log_scale is isotropic (anisotropy <= 1e-3)")
    # quaternions: always finite & non-zero; optionally require unit norm
    rot = np.asarray(data["rot"], dtype=np.float64)
    qn = np.linalg.norm(rot, axis=1)
    if not np.isfinite(qn).all() or np.any(qn <= 0.0):
        errors.append("quaternion has zero or non-finite norm")
    elif require_unit_quat and np.any(np.abs(qn - 1.0) > 1e-5):
        errors.append("quaternion is not normalized")
    # covariance symmetry & positive (semi-)definiteness
    for i in range(len(data["xyz"])):
        Rq = gs.rotmat_from_quat(rot[i])
        diag_var = np.exp(2.0 * np.clip(sc[i], -350.0, 350.0))
        cov = Rq @ np.diag(diag_var) @ Rq.T
        if np.max(np.abs(cov - cov.T)) > 1e-9 * max(1.0, float(np.max(diag_var))):
            errors.append(f"covariance {i} not symmetric")
            break
        eigs = np.linalg.eigvalsh(cov)
        if min_eigval > 0.0:
            if float(eigs[0]) <= float(min_eigval):
                errors.append(f"covariance {i} not positive definite")
                break
        else:
            tol = -1e-12 * max(1.0, float(eigs[-1]))
            if float(eigs[0]) < tol or float(eigs[-1]) <= 0.0:
                errors.append(f"covariance {i} degenerate or negative eigenvalue")
                break
    # random proper Sim(3) forward/inverse roundtrip
    rng = np.random.default_rng(int(sim3_seed))
    A = rng.normal(size=(3, 3))
    U, _, Vt = np.linalg.svd(A)
    Rs = U @ Vt
    if np.linalg.det(Rs) < 0:
        U[:, -1] *= -1
        Rs = U @ Vt
    ts = rng.normal(size=3)
    ss = 1.7
    forward = gs.transform_gaussians_sim3(data, Rs, ts, ss)
    Ri, ti, si = gs.invert_sim3(Rs, ts, ss)
    back = gs.transform_gaussians_sim3(forward, Ri, ti, si)
    rt = {
        "xyz": _max_abs(back["xyz"], data["xyz"]),
        "scale": _max_abs(back["scale"], data["scale"]),
        "f_dc": _max_abs(back["f_dc"], data["f_dc"]),
        "f_rest": _max_abs(back["f_rest"], data["f_rest"]),
        "opacity": _max_abs(back["opacity"], data["opacity"]),
    }
    if data["normals"] is not None:
        rt["normals"] = _max_abs(back["normals"], data["normals"])
    # quaternions may flip sign; compare rotation matrices
    max_q = 0.0
    for i in range(len(rot)):
        max_q = max(
            max_q,
            float(
                np.max(np.abs(gs.rotmat_from_quat(back["rot"][i]) - gs.rotmat_from_quat(rot[i])))
            ),
        )
    rt["quat_rotmat"] = max_q
    max_roundtrip = max(rt.values())
    if max_roundtrip > 1e-5:
        errors.append(f"Sim(3) roundtrip error {max_roundtrip:.3e} > 1e-5")
    # 200 unit direction SH invariance
    dirs = rng.normal(size=(int(n_dirs), 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    deg = int(data["sh_degree"])
    a = gs.eval_sh_graphdeco(data["f_dc"], data["f_rest"], dirs, deg)
    b = gs.eval_sh_graphdeco(forward["f_dc"], forward["f_rest"], dirs @ Rs.T, deg)
    c = gs.eval_sh_graphdeco(back["f_dc"], back["f_rest"], dirs, deg)
    max_sh = max(float(np.max(np.abs(a - b))), float(np.max(np.abs(a - c))))
    if max_sh > 1e-5:
        errors.append(f"SH invariance error {max_sh:.3e} > 1e-5")
    report.update(
        {
            "valid": not errors,
            "errors": errors,
            "count": int(data["count"]),
            "sh_degree": int(data["sh_degree"]),
            "properties": list(data["properties"]),
            "conventions": dict(data["conventions"]),
            "raw_quat_norm_range": [float(np.min(qn)), float(np.max(qn))],
            "log_scale_range": [float(np.min(sc)), float(np.max(sc))],
            "require_anisotropic": bool(require_anisotropic),
            "require_unit_quat": bool(require_unit_quat),
            "min_eigval": float(min_eigval),
            "max_roundtrip_error": max_roundtrip,
            "roundtrip_components": rt,
            "max_sh_error": max_sh,
            "sim3_seed": int(sim3_seed),
            "n_dirs": int(n_dirs),
            "hardware_verified": False,
        }
    )
    if errors:
        raise PLYContractError("CONTRACT_VIOLATION", "; ".join(errors), report)
    report["checks"] = [
        "properties",
        "opacity_sigmoid",
        "log_scale_anisotropic" if require_anisotropic else "log_scale_finite",
        "quat_normalized" if require_unit_quat else "quat_nonzero",
        "covariance_pd" if min_eigval > 0.0 else "covariance_psd_real",
        "sim3_roundtrip",
        "sh_invariance_200_dirs",
    ]
    return report


def verify_gsplat_rasterization(ply_path, *, device="cuda"):
    """Deferred optional GPU hook; never imports torch/gsplat at module load."""
    report = {
        "hardware_verified": False,
        "ply_path": str(ply_path),
        "available": False,
        "status": "UNAVAILABLE",
    }
    try:
        import torch  # type: ignore
        import gsplat  # type: ignore
    except Exception as exc:  # ImportError or broken install
        report["reason"] = f"{type(exc).__name__}: {exc}"
        return report
    report["torch"] = getattr(torch, "__version__", "unknown")
    report["gsplat"] = getattr(gsplat, "__version__", "unknown")
    if not torch.cuda.is_available():
        report["status"] = "UNAVAILABLE"
        report["reason"] = "torch.cuda.is_available() is false"
        return report
    try:
        gs.read_gaussian_ply(ply_path)
    except Exception as exc:
        report["status"] = "PLY_INVALID"
        report["reason"] = str(exc)
        return report
    report["available"] = True
    report["status"] = "READY_NOT_EXECUTED"
    report["note"] = (
        "torch/gsplat and CUDA are available; this offline hook validates the "
        "PLY only. Run renderer-specific rasterization separately."
    )
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generate-asset", metavar="PLY", help="write known compatibility asset")
    ap.add_argument("--verify-cpu", metavar="PLY", help="strict CPU contract check")
    ap.add_argument("--verify-gsplat", metavar="PLY", help="optional GPU hook")
    ap.add_argument("--multi", action="store_true", help="multi-gaussian generated asset")
    ap.add_argument(
        "--real-export",
        action="store_true",
        help="allow unnormalized raw quats & thin flat splats from real Splatfacto exports",
    )
    args = ap.parse_args(argv)
    if not any((args.generate_asset, args.verify_cpu, args.verify_gsplat)):
        ap.error("one of --generate-asset/--verify-cpu/--verify-gsplat is required")
    out = {"hardware_verified": False}
    rc = 0
    if args.generate_asset:
        out["generate"] = generate_asset(args.generate_asset, multi=args.multi)
    if args.verify_cpu:
        try:
            if args.real_export:
                out["cpu"] = verify_graphdeco_ply_contract(
                    args.verify_cpu,
                    require_anisotropic=False,
                    require_unit_quat=False,
                    min_eigval=0.0,
                )
            else:
                out["cpu"] = verify_graphdeco_ply_contract(args.verify_cpu)
        except PLYContractError as exc:
            out["cpu"] = exc.report
            out["cpu"]["error"] = str(exc)
            rc = 1
    if args.verify_gsplat:
        out["gsplat"] = verify_gsplat_rasterization(args.verify_gsplat)
    print(json.dumps(out, indent=2), flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
