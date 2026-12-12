"""Graphdeco 3DGS PLY I/O and proper Sim(3) / real-SH transforms.

Pure CPU, standard library + numpy.  No GPU, server, model or hardware imports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

# Graphdeco / gsplat real SH constants and ordering (C0..C3).
SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = np.array(
    [
        1.0925484305920792,
        -1.0925484305920792,
        0.31539156525252005,
        -1.0925484305920792,
        0.5462742152960396,
    ],
    dtype=np.float64,
)
SH_C3 = np.array(
    [
        -0.5900435899266435,
        2.890611442640554,
        -0.4570457994644658,
        0.3731763325901154,
        -0.4570457994644658,
        1.445305721320277,
        -0.5900435899266435,
    ],
    dtype=np.float64,
)

CONVENTIONS = {
    "opacity": "logit",
    "scale": "log",
    "quat": "wxyz",
    "sh_layout": "channel_major",
}
SH_COUNTS = {0: 0, 1: 3, 2: 8, 3: 15}  # per colour channel
SH_TOTAL = {d: 3 * k for d, k in SH_COUNTS.items()}


class PLYError(ValueError):
    pass


class Sim3Error(ValueError):
    pass


# ---------------------------------------------------------------------------
# PLY
# ---------------------------------------------------------------------------
def _decode_header(raw):
    marker = raw.find(b"end_header")
    if marker < 0:
        raise PLYError("PLY missing end_header")
    end = marker + len(b"end_header")
    while raw[end : end + 1] in (b"\n", b"\r"):
        end += 1
    try:
        header = raw[:end].decode("ascii")
    except UnicodeDecodeError as exc:
        raise PLYError("PLY header is not ASCII") from exc
    lines = [ln.strip() for ln in header.splitlines() if ln.strip()]
    if not lines or lines[0].lower() != "ply":
        raise PLYError("not a PLY file")
    fmt = None
    count = None
    props = []
    for ln in lines[1:]:
        parts = ln.split()
        if parts[0] == "format":
            fmt = parts[1] if len(parts) > 1 else None
        elif parts[0] == "element" and len(parts) == 3 and parts[1] == "vertex":
            try:
                count = int(parts[2])
            except ValueError as exc:
                raise PLYError("bad vertex count") from exc
        elif parts[0] == "property":
            if len(parts) != 3:
                raise PLYError(f"unsupported property line: {ln}")
            if parts[1] != "float":
                raise PLYError(f"only float properties are supported, got {parts[1]}")
            props.append(parts[2])
        elif parts[0] in ("comment", "obj_info"):
            continue
    if fmt != "binary_little_endian":
        raise PLYError("only binary_little_endian PLY is supported")
    if count is None:
        raise PLYError("missing vertex element")
    if count < 1:
        raise PLYError("vertex element is empty")
    if not props:
        raise PLYError("no vertex properties")
    return count, props, end


def _canonical_properties(has_normals, rest_count):
    props = ["x", "y", "z"]
    if has_normals:
        props += ["nx", "ny", "nz"]
    props += ["f_dc_0", "f_dc_1", "f_dc_2"]
    props += [f"f_rest_{i}" for i in range(rest_count)]
    props += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    return props


def _validate_property_layout(props):
    has_normals = "nx" in props
    if has_normals and not all(n in props for n in ("ny", "nz")):
        raise PLYError("partial normal properties")
    if "nx" not in props and any(n in props for n in ("ny", "nz")):
        raise PLYError("partial normal properties")
    if props[:3] != ["x", "y", "z"]:
        raise PLYError("x,y,z must be the first properties")
    rest = [p for p in props if p.startswith("f_rest_")]
    rest_count = len(rest)
    if rest_count % 3:
        raise PLYError("f_rest count must be 3*K")
    k = rest_count // 3
    degree = 0 if k == 0 else {v: d for d, v in SH_COUNTS.items() if d > 0}.get(k)
    if degree is None:
        raise PLYError(f"unsupported SH rest count K={k}; expected 0/3/8/15")
    expected = _canonical_properties(has_normals, rest_count)
    if props != expected:
        raise PLYError(f"unexpected PLY property order/names; expected {expected}, got {props}")
    return degree, has_normals, rest_count


def _check_finite(name, arr):
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN/Inf")


def read_gaussian_ply(path):
    """Read a Graphdeco binary little-endian 3DGS PLY.

    Returns a dict with ``xyz``, optional ``normals``, ``f_dc``,
    ``f_rest`` (N,3,K channel-major), ``opacity`` (N,1 logit),
    ``scale`` (N,3 log), ``rot`` (N,4 wxyz), ``sh_degree``,
    ``properties`` and ``conventions``.
    """
    raw = Path(path).read_bytes()
    count, props, data_start = _decode_header(raw)
    degree, has_normals, rest_count = _validate_property_layout(props)
    dtype = np.dtype([(p, "<f4") for p in props])
    need = count * dtype.itemsize
    if len(raw) - data_start != need:
        raise PLYError(
            f"binary payload size {len(raw) - data_start} != {need} for {count} vertices"
        )
    arr = np.frombuffer(raw, dtype=dtype, count=count, offset=data_start)

    def col(name):
        return np.array(arr[name], dtype=np.float32, copy=True)

    xyz = np.stack([col("x"), col("y"), col("z")], axis=1)
    normals = np.stack([col("nx"), col("ny"), col("nz")], axis=1) if has_normals else None
    f_dc = np.stack([col("f_dc_0"), col("f_dc_1"), col("f_dc_2")], axis=1)
    rest_names = [f"f_rest_{i}" for i in range(rest_count)]
    flat = (
        np.stack([col(n) for n in rest_names], axis=1)
        if rest_count
        else np.zeros((count, 0), np.float32)
    )
    f_rest = flat.reshape(count, 3, rest_count // 3) if rest_count else flat.reshape(count, 3, 0)
    opacity = col("opacity").reshape(count, 1)
    scale = np.stack([col("scale_0"), col("scale_1"), col("scale_2")], axis=1)
    rot = np.stack([col("rot_0"), col("rot_1"), col("rot_2"), col("rot_3")], axis=1)
    for name, a in (
        ("xyz", xyz),
        ("f_dc", f_dc),
        ("f_rest", f_rest),
        ("opacity", opacity),
        ("scale", scale),
        ("rot", rot),
    ):
        _check_finite(name, a)
    if normals is not None:
        _check_finite("normals", normals)
    qn = np.linalg.norm(rot.astype(np.float64), axis=1)
    if not np.isfinite(qn).all() or (qn <= 0).any():
        raise ValueError("quaternion with zero/non-finite norm")
    return {
        "count": int(count),
        "xyz": xyz,
        "normals": normals,
        "f_dc": f_dc,
        "f_rest": f_rest,
        "opacity": opacity,
        "scale": scale,
        "rot": rot,
        "sh_degree": int(degree),
        "properties": list(props),
        "conventions": dict(CONVENTIONS),
    }


def _as_xyz(data):
    xyz = np.asarray(data["xyz"], dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("xyz must be (N,3)")
    if len(xyz) < 1:
        raise ValueError("empty gaussian set")
    _check_finite("xyz", xyz)
    return xyz


def _flatten_rest(f_rest, count, degree):
    k = SH_COUNTS[degree]
    if f_rest is None:
        if k:
            raise ValueError("f_rest is required for non-zero SH degree")
        return np.zeros((count, 0), np.float64)
    a = np.asarray(f_rest, dtype=np.float64)
    if a.size == 0:
        if k:
            raise ValueError("f_rest is empty")
        return a.reshape(count, 0)
    if a.ndim == 3:
        if a.shape != (count, 3, k):
            raise ValueError(f"f_rest must be (N,3,{k}), got {a.shape}")
        return a.reshape(count, 3 * k)
    if a.ndim == 2 and a.shape == (count, 3 * k):
        return a
    raise ValueError(f"f_rest shape {a.shape} does not match N={count}, degree={degree}")


def write_gaussian_ply(path, data):
    """Write a Graphdeco binary little-endian 3DGS PLY.

    ``data`` follows ``read_gaussian_ply`` (``f_rest`` may be (N,3,K) or
    (N,3K)).  Returns a receipt with SHA256 and conventions.
    """
    path = Path(path)
    xyz = _as_xyz(data)
    count = len(xyz)
    degree = int(data.get("sh_degree", 3))
    if degree not in SH_COUNTS:
        raise ValueError("sh_degree must be 0/1/2/3")
    k = SH_COUNTS[degree]
    normals = data.get("normals")
    if normals is not None:
        normals = np.asarray(normals, dtype=np.float64)
        if normals.shape != (count, 3):
            raise ValueError("normals must be (N,3)")
        _check_finite("normals", normals)
    f_dc = np.asarray(data["f_dc"], dtype=np.float64)
    if f_dc.shape != (count, 3):
        raise ValueError("f_dc must be (N,3)")
    _check_finite("f_dc", f_dc)
    f_rest_flat = _flatten_rest(data.get("f_rest"), count, degree)
    opacity = np.asarray(data["opacity"], dtype=np.float64).reshape(-1)
    scale = np.asarray(data["scale"], dtype=np.float64)
    rot = np.asarray(data["rot"], dtype=np.float64)
    if opacity.shape != (count,):
        raise ValueError("opacity must have N values")
    if scale.shape != (count, 3):
        raise ValueError("scale must be (N,3)")
    if rot.shape != (count, 4):
        raise ValueError("rot must be (N,4)")
    for name, a in (("opacity", opacity), ("scale", scale), ("rot", rot)):
        _check_finite(name, a)
    qn = np.linalg.norm(rot, axis=1)
    if (qn <= 0).any():
        raise ValueError("quaternion with zero norm")
    props = data.get("properties")
    expected = _canonical_properties(normals is not None, 3 * k)
    if props is None:
        props = expected
    else:
        props = list(props)
        if props != expected:
            raise ValueError(f"properties do not match expected layout {expected}")
    dtype = np.dtype([(p, "<f4") for p in props])
    out = np.empty(count, dtype=dtype)
    out["x"], out["y"], out["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if normals is not None:
        out["nx"], out["ny"], out["nz"] = normals[:, 0], normals[:, 1], normals[:, 2]
    for j, name in enumerate(("f_dc_0", "f_dc_1", "f_dc_2")):
        out[name] = f_dc[:, j]
    for i in range(3 * k):
        out[f"f_rest_{i}"] = f_rest_flat[:, i]
    out["opacity"] = opacity
    for j, name in enumerate(("scale_0", "scale_1", "scale_2")):
        out[name] = scale[:, j]
    for j, name in enumerate(("rot_0", "rot_1", "rot_2", "rot_3")):
        out[name] = rot[:, j]
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {count}"]
    header += [f"property float {p}" for p in props]
    header.append("end_header")
    blob = ("\n".join(header) + "\n").encode("ascii") + out.tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    sha = hashlib.sha256(blob).hexdigest()
    return {
        "path": str(path),
        "sha256": sha,
        "count": count,
        "sh_degree": degree,
        "properties": props,
        "conventions": dict(CONVENTIONS),
    }


# ---------------------------------------------------------------------------
# Sim(3), quaternions, cameras
# ---------------------------------------------------------------------------
def validate_proper_sim3(R, t, s):
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    if R.shape != (3, 3):
        raise Sim3Error("R must be 3x3")
    if t.shape != (3,):
        raise Sim3Error("t must be length-3")
    if not np.isfinite(R).all() or not np.isfinite(t).all() or not np.isfinite(s):
        raise Sim3Error("Sim(3) contains NaN/Inf")
    if np.max(np.abs(R.T @ R - np.eye(3))) >= 1e-5:
        raise Sim3Error("R is not orthogonal within 1e-5")
    det = float(np.linalg.det(R))
    if det <= 0:
        raise Sim3Error("det(R) <= 0: reflection is not a proper rotation")
    if abs(det - 1.0) > 1e-4:
        raise Sim3Error("det(R) is not close to +1")
    if not (isinstance(s, (int, float, np.floating)) and math.isfinite(float(s)) and float(s) > 0):
        raise Sim3Error("scale s must be finite and > 0")
    return R, t, float(s)


def compose_sim3(R2, t2, s2, R1, t1, s1):
    R2, t2, s2 = validate_proper_sim3(R2, t2, s2)
    R1, t1, s1 = validate_proper_sim3(R1, t1, s1)
    R = R2 @ R1
    s = s2 * s1
    t = s2 * (R2 @ t1) + t2
    return validate_proper_sim3(R, t, s)


def invert_sim3(R, t, s):
    R, t, s = validate_proper_sim3(R, t, s)
    Ri = R.T
    ti = -(1.0 / s) * (R.T @ t)
    return validate_proper_sim3(Ri, ti, 1.0 / s)


def transform_camera_poses_sim3(c2w_list, R, t, s):
    """Apply Sim(3) to camera-to-world poses.

    ``t' = s R t_cam + t_sim`` and ``R' = R @ R_cam``; camera-space
    points and depths scale by ``s``.
    """
    R, t, s = validate_proper_sim3(R, t, s)
    out = []
    for pose in c2w_list:
        P = np.asarray(pose, dtype=np.float64)
        if P.shape not in ((4, 4), (3, 4)):
            raise ValueError("camera pose must be 4x4 or 3x4")
        Rc = P[:3, :3]
        tc = P[:3, 3]
        if np.max(np.abs(Rc.T @ Rc - np.eye(3))) > 1e-5 or np.linalg.det(Rc) <= 0:
            raise ValueError("camera pose rotation is not proper")
        out.append(
            np.block(
                [[R @ Rc, (s * (R @ tc) + t).reshape(3, 1)], [np.zeros((1, 3)), np.ones((1, 1))]]
            )
        )
    return out


def rotmat_from_quat(q):
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (4,):
        raise ValueError("quaternion must be wxyz length 4")
    n = np.linalg.norm(q)
    if not np.isfinite(n) or n <= 0:
        raise ValueError("zero/non-finite quaternion")
    w, x, y, z = q / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_from_rotmat(R):
    R = np.asarray(R, dtype=np.float64)
    if R.shape != (3, 3):
        raise ValueError("R must be 3x3")
    tr = float(np.trace(R))
    if tr > 0:
        S = math.sqrt(tr + 1.0) * 2
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        S = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / S
        x = 0.25 * S
        y = (R[0, 1] + R[1, 0]) / S
        z = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / S
        x = (R[0, 1] + R[1, 0]) / S
        y = 0.25 * S
        z = (R[1, 2] + R[2, 1]) / S
    else:
        S = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / S
        x = (R[0, 2] + R[2, 0]) / S
        y = (R[1, 2] + R[2, 1]) / S
        z = 0.25 * S
    q = np.array([w, x, y, z], dtype=np.float64)
    q /= np.linalg.norm(q)
    return q


def quat_mul(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != (4,) or b.shape != (4,):
        raise ValueError("quaternions must be wxyz length 4")
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )


# ---------------------------------------------------------------------------
# Real SH (Graphdeco / gsplat basis) and exact SH rotation
# ---------------------------------------------------------------------------
def _sh_basis(dirs):
    d = np.asarray(dirs, dtype=np.float64)
    if d.ndim != 2 or d.shape[1] != 3:
        raise ValueError("dirs must be (M,3)")
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    x2, y2, z2 = x * x, y * y, z * z
    xy, yz, xz = x * y, y * z, x * z
    b = np.zeros((16, len(d)), dtype=np.float64)
    b[0] = SH_C0
    b[1] = -SH_C1 * y
    b[2] = SH_C1 * z
    b[3] = -SH_C1 * x
    b[4] = SH_C2[0] * xy
    b[5] = SH_C2[1] * yz
    b[6] = SH_C2[2] * (2 * z2 - x2 - y2)
    b[7] = SH_C2[3] * xz
    b[8] = SH_C2[4] * (x2 - y2)
    b[9] = SH_C3[0] * y * (3 * x2 - y2)
    b[10] = SH_C3[1] * xy * z
    b[11] = SH_C3[2] * y * (4 * z2 - x2 - y2)
    b[12] = SH_C3[3] * z * (2 * z2 - 3 * x2 - 3 * y2)
    b[13] = SH_C3[4] * x * (4 * z2 - x2 - y2)
    b[14] = SH_C3[5] * z * (x2 - y2)
    b[15] = SH_C3[6] * x * (x2 - 3 * y2)
    return b


def _fibonacci_dirs(n):
    i = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5.0**0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)


_SH_ROT_CACHE = {}


def _sh_rotation_matrix(R, degree):
    key = (degree, tuple(np.round(np.asarray(R, dtype=np.float64).ravel(), 14)))
    if key in _SH_ROT_CACHE:
        return _SH_ROT_CACHE[key]
    dirs = _fibonacci_dirs(64)
    B = _sh_basis(dirs)[1:]
    Brot = _sh_basis(dirs @ R.T)[1:]
    # B(R d) = A B(d), so c' = A^{-T} c.  Solve B_rot^T M = B^T for M.
    M, *_ = np.linalg.lstsq(Brot.T, B.T, rcond=None)
    # Each l is an irreducible block; keep the exact block-diagonal part.
    full = np.zeros((15, 15), dtype=np.float64)
    for l in range(1, degree + 1):
        start = l * l - 1
        k = 2 * l + 1
        full[start : start + k, start : start + k] = M[start : start + k, start : start + k]
    _SH_ROT_CACHE[key] = full
    return full


def rotate_sh_coefficients(f_rest, R, sh_degree):
    """Rotate channel-major real SH coefficients by proper rotation R.

    ``f_rest`` may be (N,3,K) or (N,3K); the same shape is returned.
    """
    degree = int(sh_degree)
    if degree not in (0, 1, 2, 3):
        raise ValueError("sh_degree must be 0/1/2/3")
    R, _t, _s = validate_proper_sim3(R, np.zeros(3), 1.0)
    original = np.asarray(f_rest, dtype=np.float64)
    if original.ndim == 2:
        n = original.shape[0]
        if original.shape[1] != 3 * SH_COUNTS[degree]:
            raise ValueError("f_rest does not match sh_degree")
        a = original.reshape(n, 3, SH_COUNTS[degree])
        flat_out = True
    elif original.ndim == 3:
        if original.shape[1] != 3 or original.shape[2] != SH_COUNTS[degree]:
            raise ValueError("f_rest does not match sh_degree")
        a = original
        flat_out = False
    else:
        raise ValueError("f_rest must be 2D or 3D")
    if degree == 0:
        return original.copy()
    M = _sh_rotation_matrix(R, degree)[: SH_COUNTS[degree], : SH_COUNTS[degree]]
    out = a.copy()
    for ch in range(3):
        out[:, ch, :] = a[:, ch, :] @ M.T
    return out.reshape(original.shape) if flat_out else out


def eval_sh_graphdeco(f_dc, f_rest, dirs, sh_degree):
    """Evaluate Graphdeco/gsplat real SH.

    ``f_dc`` (N,3), ``f_rest`` (N,3,K) or (N,3K), ``dirs`` (M,3) or (3,).
    Returns (N,M,3); a single 1-D direction returns (N,3).
    """
    degree = int(sh_degree)
    if degree not in (0, 1, 2, 3):
        raise ValueError("sh_degree must be 0/1/2/3")
    f_dc = np.asarray(f_dc, dtype=np.float64)
    single_gaussian = f_dc.ndim == 1
    if single_gaussian:
        if f_dc.shape != (3,):
            raise ValueError("f_dc must be (N,3) or (3,)")
        f_dc = f_dc.reshape(1, 3)
    elif f_dc.ndim != 2 or f_dc.shape[1] != 3:
        raise ValueError("f_dc must be (N,3)")
    n = len(f_dc)
    k = SH_COUNTS[degree]
    if f_rest is None:
        if degree != 0:
            raise ValueError("f_rest is required for non-zero SH degree")
        fr = np.zeros((n, 3, 0))
    else:
        fr = np.asarray(f_rest, dtype=np.float64)
        if single_gaussian:
            if fr.ndim == 1 and fr.size == 3 * k:
                fr = fr.reshape(1, 3, k)
            elif fr.ndim == 2 and fr.shape == (3, k):
                fr = fr.reshape(1, 3, k)
    if degree == 0:
        if fr.size != 0:
            raise ValueError("sh_degree=0 requires empty f_rest")
    if fr.ndim == 2:
        if fr.shape != (n, 3 * k):
            raise ValueError("f_rest does not match sh_degree")
        fr = fr.reshape(n, 3, k)
    elif fr.ndim == 3:
        if fr.shape != (n, 3, k):
            raise ValueError("f_rest does not match sh_degree")
    else:
        raise ValueError("f_rest must be 2D or 3D")
    d = np.asarray(dirs, dtype=np.float64)
    single = d.ndim == 1
    if single:
        d = d.reshape(1, 3)
    if d.ndim != 2 or d.shape[1] != 3:
        raise ValueError("dirs must be (M,3) or (3,)")
    basis = _sh_basis(d)
    colours = f_dc[:, None, :] * basis[0][None, :, None]
    for j in range(k):
        colours += fr[:, :, j][:, None, :] * basis[j + 1][None, :, None]
    out = colours[:, 0, :] if single else colours
    if single_gaussian:
        out = out[0]
    return out


# ---------------------------------------------------------------------------
# Gaussian asset transform
# ---------------------------------------------------------------------------
def transform_gaussians_sim3(ply_data, R, t, s):
    R, t, s = validate_proper_sim3(R, t, s)
    data = dict(ply_data)
    xyz = np.asarray(data["xyz"], dtype=np.float64)
    mu = s * (xyz @ R.T) + t
    scale = np.asarray(data["scale"], dtype=np.float64) + math.log(s)
    rot = np.asarray(data["rot"], dtype=np.float64)
    qr = quat_from_rotmat(R)
    aw, ax, ay, az = qr
    bw, bx, by, bz = rot[:, 0], rot[:, 1], rot[:, 2], rot[:, 3]
    qout = np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=1,
    )
    norms = np.linalg.norm(qout, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("transformed quaternion has zero norm")
    qout = qout / norms
    out = dict(data)
    out["xyz"] = mu
    out["scale"] = scale
    out["rot"] = qout
    degree = int(data.get("sh_degree", 3))
    if degree not in SH_COUNTS:
        raise ValueError("sh_degree must be 0/1/2/3")
    fr = data.get("f_rest")
    if degree == 0:
        out["f_rest"] = np.zeros((len(xyz), 3, 0))
    else:
        out["f_rest"] = rotate_sh_coefficients(fr, R, degree)
    normals = data.get("normals")
    if normals is not None:
        n = np.asarray(normals, dtype=np.float64)
        if n.shape != (len(xyz), 3):
            raise ValueError("normals must be (N,3)")
        out["normals"] = n @ R.T
    else:
        out["normals"] = None
    out["conventions"] = dict(CONVENTIONS)
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _load_transform(path):
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    R = np.asarray(obj["R"], dtype=np.float64)
    if R.size == 9:
        R = R.reshape(3, 3)
    t = np.asarray(obj["t"], dtype=np.float64).reshape(3)
    s = float(obj["s"])
    return validate_proper_sim3(R, t, s), obj


def main(argv=None):
    ap = argparse.ArgumentParser(description="Transform a Graphdeco 3DGS PLY by a proper Sim(3).")
    ap.add_argument("--input-ply", required=True)
    ap.add_argument("--output-ply", required=True)
    ap.add_argument("--transform-json", required=True)
    ap.add_argument("--receipt-json", required=True)
    args = ap.parse_args(argv)
    (R, t, s), raw_transform = _load_transform(args.transform_json)
    data = read_gaussian_ply(args.input_ply)
    out = transform_gaussians_sim3(data, R, t, s)
    receipt = write_gaussian_ply(args.output_ply, out)
    input_sha = hashlib.sha256(Path(args.input_ply).read_bytes()).hexdigest()
    receipt["input_ply"] = str(args.input_ply)
    receipt["output_ply"] = str(args.output_ply)
    receipt["input_sha256"] = input_sha
    receipt["transform"] = raw_transform
    receipt["hardware_verified"] = False
    Path(args.receipt_json).write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
