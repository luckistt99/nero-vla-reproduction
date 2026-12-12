"""Splatfacto training/export wrapper, post-export validation and NAS archive.

Pure CPU; external ns-train/ns-export are invoked with subprocess, but all
preflight/validation/archive logic and unit tests run offline with --dry-run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

try:  # script and module use
    from . import transform_gaussian_ply as gs
except ImportError:  # pragma: no cover - direct script import
    import transform_gaussian_ply as gs


class NerfstudioInputError(ValueError):
    def __init__(self, code, message):
        super().__init__(f"{code}: {message}")
        self.code = code


class ArchiveError(ValueError):
    pass


def _sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _ply_vertex_count(path):
    """Read only the PLY header; supports ASCII and binary PLY."""
    path = Path(path)
    raw = path.read_bytes()
    marker = raw.find(b"end_header")
    if marker < 0:
        raise NerfstudioInputError("SPARSE_PLY_BAD_HEADER", f"{path} has no end_header")
    end = marker + len(b"end_header")
    while raw[end : end + 1] in (b"\n", b"\r"):
        end += 1
    try:
        header = raw[:end].decode("ascii")
    except UnicodeDecodeError as exc:
        raise NerfstudioInputError("SPARSE_PLY_BAD_HEADER", "header is not ASCII") from exc
    lines = [ln.strip() for ln in header.splitlines() if ln.strip()]
    fmt = None
    count = None
    for ln in lines[1:]:
        parts = ln.split()
        if parts[0] == "format":
            fmt = parts[1] if len(parts) > 1 else None
        elif parts[0] == "element" and len(parts) == 3 and parts[1] == "vertex":
            try:
                count = int(parts[2])
            except ValueError as exc:
                raise NerfstudioInputError("SPARSE_PLY_BAD_HEADER", "bad vertex count") from exc
    if fmt not in ("ascii", "binary_little_endian", "binary_big_endian"):
        raise NerfstudioInputError("SPARSE_PLY_BAD_FORMAT", f"unsupported PLY format {fmt!r}")
    if count is None:
        raise NerfstudioInputError("SPARSE_PLY_BAD_HEADER", "missing vertex element")
    payload = raw[end:]
    if count <= 0 or len(payload) <= 0:
        raise NerfstudioInputError("SPARSE_PLY_EMPTY", "sparse PLY has no vertices/payload")
    if fmt == "ascii" and not payload.strip():
        raise NerfstudioInputError("SPARSE_PLY_EMPTY", "ASCII sparse PLY has no rows")
    return count


def _resolve(ns_dir, p):
    p = Path(p)
    return p if p.is_absolute() else (Path(ns_dir) / p)


def validate_nerfstudio_inputs(ns_dir, require_masks=False, min_sparse_points=50):
    """Strict preflight for a Nerfstudio dataset with an explicit sparse PLY."""
    ns_dir = Path(ns_dir).expanduser()
    if not ns_dir.is_dir():
        raise NerfstudioInputError("NS_DIR_MISSING", f"{ns_dir} is not a directory")
    if (
        not isinstance(min_sparse_points, int)
        or isinstance(min_sparse_points, bool)
        or min_sparse_points < 0
    ):
        raise NerfstudioInputError(
            "BAD_MIN_SPARSE_POINTS", "min_sparse_points must be a nonnegative int"
        )
    tj = ns_dir / "transforms.json"
    if not tj.is_file():
        raise NerfstudioInputError("TRANSFORMS_MISSING", f"{tj} is missing")
    try:
        transforms = json.loads(tj.read_text(encoding="utf-8"))
    except Exception as exc:
        raise NerfstudioInputError("TRANSFORMS_BAD_JSON", str(exc)) from exc
    if transforms.get("camera_convention") != "nerfstudio_opengl_c2w":
        raise NerfstudioInputError(
            "CAMERA_CONVENTION_MISMATCH",
            f"camera_convention={transforms.get('camera_convention')!r}; expected "
            "'nerfstudio_opengl_c2w'",
        )
    ply_value = transforms.get("ply_file_path")
    if not isinstance(ply_value, str) or not ply_value:
        raise NerfstudioInputError("SPARSE_PLY_PATH_MISSING", "transforms.json lacks ply_file_path")
    ply = _resolve(ns_dir, ply_value)
    if ply.suffix.lower() != ".ply" or not ply.is_file() or ply.stat().st_size <= 0:
        raise NerfstudioInputError("SPARSE_PLY_MISSING", f"{ply} is missing/empty/not .ply")
    count = _ply_vertex_count(ply)
    if count < min_sparse_points:
        raise NerfstudioInputError(
            "SPARSE_POINTS_TOO_FEW",
            f"sparse PLY has {count} vertices < min_sparse_points={min_sparse_points}",
        )
    frames = transforms.get("frames")
    if not isinstance(frames, list) or not frames:
        raise NerfstudioInputError("FRAMES_MISSING", "transforms.json has no frames")
    n = len(frames)
    eval_idx = transforms.get("eval_frame_indices")
    if eval_idx is None:
        eval_idx = []
    if not isinstance(eval_idx, list) or any(
        not isinstance(i, int) or isinstance(i, bool) or i < 0 or i >= n for i in eval_idx
    ):
        raise NerfstudioInputError(
            "EVAL_FRAME_INDEX_INVALID", f"eval_frame_indices must be ints in [0,{n})"
        )
    if len(set(eval_idx)) != len(eval_idx):
        raise NerfstudioInputError("EVAL_FRAME_INDEX_INVALID", "duplicate eval_frame_indices")
    masks = []
    if require_masks:
        for i, frame in enumerate(frames):
            mp = frame.get("mask_path") if isinstance(frame, dict) else None
            if not isinstance(mp, str) or not mp:
                raise NerfstudioInputError("MASK_MISSING", f"frame {i} has no mask_path")
            mpath = _resolve(ns_dir, mp)
            if not mpath.is_file() or mpath.stat().st_size <= 0:
                raise NerfstudioInputError("MASK_MISSING", f"frame {i} mask {mpath} missing/empty")
            masks.append(str(mpath))
    return {
        "ns_dir": str(ns_dir.resolve()),
        "transforms_json": str(tj.resolve()),
        "camera_convention": transforms["camera_convention"],
        "num_frames": n,
        "sparse_ply": str(ply.resolve()),
        "sparse_points": int(count),
        "min_sparse_points": int(min_sparse_points),
        "eval_frame_indices": list(eval_idx),
        "masks_required": bool(require_masks),
        "masks": masks,
    }


def build_splatfacto_train_cmd(
    ns_dir,
    output_dir,
    *,
    ns_train_bin,
    max_num_iterations=30000,
    sh_degree=3,
    disable_auto_orient=True,
    disable_auto_scale=True,
):
    """Build an explicit, reproducible ns-train splatfacto command."""
    ns_dir = str(Path(ns_dir))
    output_dir = str(Path(output_dir))
    cmd = [
        str(ns_train_bin),
        "splatfacto",
        "--data",
        ns_dir,
        "--output-dir",
        output_dir,
        "--max-num-iterations",
        str(int(max_num_iterations)),
        "--pipeline.model.sh-degree",
        str(int(sh_degree)),
        "nerfstudio-data",
        "--data",
        ns_dir,
        "--load-3D-points",
        "True",
    ]
    if disable_auto_orient:
        cmd += ["--orientation-method", "none"]
    else:
        cmd += ["--orientation-method", "up"]
    if disable_auto_scale:
        cmd += ["--center-method", "none", "--auto-scale-poses", "False"]
    else:
        cmd += ["--center-method", "poses", "--auto-scale-poses", "True"]
    return cmd


def build_splatfacto_export_cmd(config_yml, export_dir, *, ns_export_bin):
    return [
        str(ns_export_bin),
        "gaussian-splat",
        "--load-config",
        str(Path(config_yml)),
        "--output-dir",
        str(Path(export_dir)),
    ]


def _sim3_from_mapping(obj, prefix=""):
    keys = {"R": prefix + "R", "t": prefix + "t", "s": prefix + "s"}
    if not all(k in obj for k in keys.values()):
        return None
    R = np.asarray(obj[keys["R"]], dtype=np.float64)
    if R.size == 9:
        R = R.reshape(3, 3)
    t = np.asarray(obj[keys["t"]], dtype=np.float64).reshape(3)
    s = float(obj[keys["s"]])
    return gs.validate_proper_sim3(R, t, s)


def _compose_ns_to_base(T_ns, ns_scale, R_sb, t_sb, s_sb):
    """p_ns = ns_scale*(R_ns p + t_ns); compose with SfM->Base (numpy only)."""
    T = np.asarray(T_ns, dtype=np.float64)
    R_ns, t_ns = T[:, :3], T[:, 3]
    R_out = R_sb @ R_ns.T
    t_out = t_sb - s_sb * (R_sb @ (R_ns.T @ t_ns))
    s_out = s_sb / float(ns_scale)
    return gs.validate_proper_sim3(R_out, t_out, s_out)


def load_alignment_sim3(alignment_json):
    """Load either direct NS->Base (R,t,s) or dataparser + SfM->Base."""
    obj = json.loads(Path(alignment_json).read_text(encoding="utf-8"))
    direct = _sim3_from_mapping(obj)
    if direct is not None:
        return direct, {"mode": "direct_ns_to_base"}
    ns = obj.get("ns_to_base")
    if isinstance(ns, dict):
        direct = _sim3_from_mapping(ns)
        if direct is not None:
            return direct, {"mode": "direct_ns_to_base"}
    dp = obj.get("dataparser_transforms")
    if isinstance(dp, str):
        dp_path = Path(dp)
        if not dp_path.is_absolute():
            dp_path = Path(alignment_json).parent / dp_path
        dp = json.loads(dp_path.read_text(encoding="utf-8"))
    if not isinstance(dp, dict) or "transform" not in dp or "scale" not in dp:
        raise ValueError("alignment_json needs R,t,s or dataparser_transforms{transform,scale}")
    T = np.asarray(dp["transform"], dtype=np.float64)
    if T.size == 12:
        T = T.reshape(3, 4)
    elif T.size == 16:
        T = T.reshape(4, 4)[:3, :]
    if T.shape != (3, 4):
        raise ValueError("dataparser transform must be 3x4")
    ns_scale = float(dp["scale"])
    sfm = obj.get("sfm_to_base")
    if not isinstance(sfm, dict):
        keys = ("R_sfm_to_base", "t_sfm_to_base", "s_sfm_to_base")
        if all(k in obj for k in keys):
            sim = _sim3_from_mapping(
                {"R": obj["R_sfm_to_base"], "t": obj["t_sfm_to_base"], "s": obj["s_sfm_to_base"]}
            )
        else:
            sim = _sim3_from_mapping(obj)
        if sim is None:
            raise ValueError("alignment_json lacks SfM->Base R,t,s")
    else:
        sim = _sim3_from_mapping(sfm)
        if sim is None:
            raise ValueError("sfm_to_base lacks R,t,s")
    R_sb, t_sb, s_sb = sim
    R_ns = T[:, :3]
    t_ns = T[:, 3]
    R_out, t_out, s_out = _compose_ns_to_base(T, ns_scale, R_sb, t_sb, s_sb)
    return (R_out, t_out, s_out), {"mode": "dataparser_then_sfm_to_base", "ns_scale": ns_scale}


def post_export_validate_and_align(raw_ply_path, *, alignment_json=None, aligned_ply_path=None):
    """Validate a Graphdeco export and optionally apply NS->Base Sim(3)."""
    raw = Path(raw_ply_path)
    raw_data = gs.read_gaussian_ply(raw)  # validates finite/quat/SH/log conventions
    receipt = {
        "valid": True,
        "hardware_verified": False,
        "raw_ply": str(raw),
        "raw_sha256": _sha256_file(raw),
        "raw_count": int(raw_data["count"]),
        "raw_sh_degree": int(raw_data["sh_degree"]),
        "raw_conventions": dict(raw_data["conventions"]),
        "aligned_ply": None,
        "aligned_sha256": None,
        "aligned_count": None,
        "aligned_sh_degree": None,
        "transform": None,
    }
    if alignment_json is None:
        return receipt
    if aligned_ply_path is None:
        raise ValueError("aligned_ply_path is required when alignment_json is provided")
    (R, t, s), meta = load_alignment_sim3(alignment_json)
    out = gs.transform_gaussians_sim3(raw_data, R, t, s)
    aligned = Path(aligned_ply_path)
    wrote = gs.write_gaussian_ply(aligned, out)
    reread = gs.read_gaussian_ply(aligned)
    receipt.update(
        {
            "aligned_ply": str(aligned),
            "aligned_sha256": wrote["sha256"],
            "aligned_count": int(reread["count"]),
            "aligned_sh_degree": int(reread["sh_degree"]),
            "transform": {"R": np.asarray(R).tolist(), "t": np.asarray(t).tolist(), "s": float(s)},
            "alignment_mode": meta,
        }
    )
    return receipt


def _iter_regular_files(inputs):
    entries = []
    for src in inputs:
        src = Path(src).expanduser()
        if src.is_symlink():
            raise ArchiveError(f"refusing symlink input: {src}")
        if src.is_file():
            entries.append((src, Path(src.name)))
        elif src.is_dir():
            for child in sorted(src.rglob("*")):
                if child.is_symlink():
                    raise ArchiveError(f"refusing symlink in directory: {child}")
                if child.is_file():
                    entries.append((child, Path(src.name) / child.relative_to(src)))
        else:
            raise ArchiveError(f"not a regular file/directory: {src}")
    rels = [str(r) for _, r in entries]
    if len(set(rels)) != len(rels):
        raise ArchiveError("duplicate relative paths in archive inputs")
    if not entries:
        raise ArchiveError("no regular files to archive")
    return entries


def archive_artifacts_to_nas(files_or_dirs, nas_dest_dir, *, verify_sha256=True):
    """Copy regular files (no symlinks) and write a verified SHA256 manifest."""
    dest_root = Path(nas_dest_dir).expanduser()
    dest_root.mkdir(parents=True, exist_ok=True)
    entries = _iter_regular_files(files_or_dirs)
    files = []
    total = 0
    now = datetime.now(timezone.utc).isoformat()
    for src, rel in entries:
        target = dest_root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink():
            raise ArchiveError(f"refusing to overwrite symlink target: {target}")
        shutil.copy2(src, target)
        if target.is_symlink() or not target.is_file():
            raise ArchiveError(f"archive target is not a regular file: {target}")
        src_sha = _sha256_file(src)
        dst_sha = _sha256_file(target)
        if verify_sha256 and src_sha != dst_sha:
            try:
                target.unlink()
            except OSError:
                pass
            raise ArchiveError(f"SHA256 mismatch for {rel}: {src_sha} != {dst_sha}")
        size = int(src.stat().st_size)
        total += size
        files.append(
            {
                "relative_path": str(rel),
                "bytes": size,
                "sha256": src_sha,
                "archived_sha256": dst_sha,
                "source": str(src),
                "archived_path": str(target),
                "archived_at": now,
            }
        )
    manifest = {
        "created_at": now,
        "nas_dest_dir": str(dest_root),
        "verify_sha256": bool(verify_sha256),
        "file_count": len(files),
        "total_bytes": total,
        "files": files,
    }
    manifest_path = dest_root / "archive_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_command(cmd, *, runner=None, dry_run=False):
    if dry_run:
        print("DRY-RUN:", " ".join(str(x) for x in cmd), flush=True)
        return 0
    if runner is not None:
        return runner(cmd)
    subprocess.run(cmd, check=True)
    return 0


def find_latest_config(output_dir):
    candidates = list(Path(output_dir).rglob("config.yml"))
    if not candidates:
        raise FileNotFoundError(f"no config.yml under {output_dir}")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def run_pipeline(
    ns_dir,
    output_dir,
    *,
    ns_train_bin,
    ns_export_bin,
    config_yml=None,
    export_dir=None,
    raw_ply=None,
    alignment_json=None,
    aligned_ply_path=None,
    require_masks=False,
    min_sparse_points=50,
    max_num_iterations=30000,
    sh_degree=3,
    disable_auto_orient=True,
    disable_auto_scale=True,
    runner=None,
    dry_run=False,
):
    inputs = validate_nerfstudio_inputs(
        ns_dir, require_masks=require_masks, min_sparse_points=min_sparse_points
    )
    train_cmd = build_splatfacto_train_cmd(
        ns_dir,
        output_dir,
        ns_train_bin=ns_train_bin,
        max_num_iterations=max_num_iterations,
        sh_degree=sh_degree,
        disable_auto_orient=disable_auto_orient,
        disable_auto_scale=disable_auto_scale,
    )
    export_dir = Path(export_dir) if export_dir is not None else Path(output_dir) / "export"
    config_path = Path(config_yml) if config_yml is not None else Path(output_dir) / "<config.yml>"
    export_cmd = build_splatfacto_export_cmd(config_path, export_dir, ns_export_bin=ns_export_bin)
    preflight = {
        "dry_run": bool(dry_run),
        "hardware_verified": False,
        "inputs": inputs,
        "train_cmd": train_cmd,
        "export_cmd": export_cmd,
    }
    if dry_run:
        return preflight
    run_command(train_cmd, runner=runner)
    if config_yml is None:
        config_path = find_latest_config(output_dir)
        export_cmd = build_splatfacto_export_cmd(
            config_path, export_dir, ns_export_bin=ns_export_bin
        )
    run_command(export_cmd, runner=runner)
    if raw_ply is None:
        raw_ply = export_dir / "splat.ply"
    post = post_export_validate_and_align(
        raw_ply, alignment_json=alignment_json, aligned_ply_path=aligned_ply_path
    )
    preflight["post_export"] = post
    return preflight


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ns-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--ns-train-bin", default="ns-train")
    ap.add_argument("--ns-export-bin", default="ns-export")
    ap.add_argument("--config-yml")
    ap.add_argument("--export-dir")
    ap.add_argument("--raw-ply")
    ap.add_argument("--alignment-json")
    ap.add_argument("--aligned-ply")
    ap.add_argument("--preflight-json")
    ap.add_argument("--archive", action="append", default=[])
    ap.add_argument("--nas-dest")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--require-masks", action="store_true")
    ap.add_argument("--min-sparse-points", type=int, default=50)
    ap.add_argument("--max-num-iterations", type=int, default=30000)
    ap.add_argument("--sh-degree", type=int, default=3)
    ap.add_argument("--allow-auto-orient", action="store_true")
    ap.add_argument("--allow-auto-scale", action="store_true")
    args = ap.parse_args(argv)
    try:
        if args.dry_run:
            result = run_pipeline(
                args.ns_dir,
                args.output_dir,
                ns_train_bin=args.ns_train_bin,
                ns_export_bin=args.ns_export_bin,
                config_yml=args.config_yml,
                export_dir=args.export_dir,
                raw_ply=args.raw_ply,
                alignment_json=args.alignment_json,
                aligned_ply_path=args.aligned_ply,
                require_masks=args.require_masks,
                min_sparse_points=args.min_sparse_points,
                max_num_iterations=args.max_num_iterations,
                sh_degree=args.sh_degree,
                disable_auto_orient=not args.allow_auto_orient,
                disable_auto_scale=not args.allow_auto_scale,
                dry_run=True,
            )
            out = (
                Path(args.preflight_json)
                if args.preflight_json
                else (Path(args.output_dir) / "preflight.json")
            )
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(json.dumps(result, indent=2), flush=True)
            return 0
        result = run_pipeline(
            args.ns_dir,
            args.output_dir,
            ns_train_bin=args.ns_train_bin,
            ns_export_bin=args.ns_export_bin,
            config_yml=args.config_yml,
            export_dir=args.export_dir,
            raw_ply=args.raw_ply,
            alignment_json=args.alignment_json,
            aligned_ply_path=args.aligned_ply,
            require_masks=args.require_masks,
            min_sparse_points=args.min_sparse_points,
            max_num_iterations=args.max_num_iterations,
            sh_degree=args.sh_degree,
            disable_auto_orient=not args.allow_auto_orient,
            disable_auto_scale=not args.allow_auto_scale,
            dry_run=False,
        )
        if args.archive:
            if not args.nas_dest:
                raise ValueError("--nas-dest is required with --archive")
            result["archive"] = archive_artifacts_to_nas(args.archive, args.nas_dest)
        print(json.dumps(result, indent=2), flush=True)
        return 0
    except (NerfstudioInputError, ArchiveError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
