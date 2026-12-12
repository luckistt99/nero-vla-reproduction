"""Official PyCOLMAP sparse SfM -> Nerfstudio OpenGL transforms.json + sparse_pc.ply.

Key contracts (aligned with GPT & Nerfstudio/COLMAP conventions):
- Runs official `pycolmap` sparse SfM (CPU-first by default so active GPU jobs are
  never disturbed; optional `--use-gpu` when GPU is idle).
- Supports explicit per-frame SfM masks (excluding moving robot/hand/board from SIFT).
- Enforces registration-ratio, single-component, and non-empty 3D point cloud gates
  so downstream Splatfacto NEVER silently falls back to random initialization.
- Converts COLMAP OpenCV world-to-camera (`+X right, +Y down, +Z forward`) cleanly to:
  1) Nerfstudio OpenGL camera-to-world (`+X right, +Y up, +Z backward`) in `transforms.json`
  2) Exact OpenCV camera-to-world in `sfm_poses_opencv.json` for `align_sfm_to_robot_base.py`.
- Creates an explicit deterministic held-out validation split (`eval_frame_indices`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
from typing import Any

import numpy as np


_OPENCV_TO_OPENGL = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)


def colmap_w2c_to_opencv_c2w(R_cw: np.ndarray, t_cw: np.ndarray) -> np.ndarray:
    """Invert COLMAP world-to-camera (R_cw, t_cw) to 4x4 OpenCV camera-to-world."""
    R_cw = np.asarray(R_cw, dtype=np.float64).reshape(3, 3)
    t_cw = np.asarray(t_cw, dtype=np.float64).reshape(3)
    if not np.isfinite(R_cw).all() or not np.isfinite(t_cw).all():
        raise ValueError("Non-finite COLMAP pose")
    if abs(float(np.linalg.det(R_cw)) - 1.0) > 1e-3:
        raise ValueError(f"Invalid rotation determinant in COLMAP pose: {np.linalg.det(R_cw):.6f}")
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = R_cw.T
    c2w[:3, 3] = -R_cw.T @ t_cw
    return c2w


def opencv_c2w_to_nerfstudio_opengl_c2w(c2w_cv: np.ndarray) -> np.ndarray:
    """Convert OpenCV camera-to-world (+X right, +Y down, +Z forward) to Nerfstudio OpenGL (+X right, +Y up, +Z back)."""
    c2w_cv = np.asarray(c2w_cv, dtype=np.float64).reshape(4, 4)
    return c2w_cv @ _OPENCV_TO_OPENGL


def nerfstudio_opengl_c2w_to_opencv_c2w(c2w_gl: np.ndarray) -> np.ndarray:
    """Inverse of `opencv_c2w_to_nerfstudio_opengl_c2w` (self-inverse diagonal flip)."""
    c2w_gl = np.asarray(c2w_gl, dtype=np.float64).reshape(4, 4)
    return c2w_gl @ _OPENCV_TO_OPENGL


def _camera_intrinsics_dict(cam: Any) -> dict[str, Any]:
    model_name = str(cam.model.name) if hasattr(cam.model, "name") else str(cam.model)
    params = [float(x) for x in cam.params]
    w, h = int(cam.width), int(cam.height)
    k1 = k2 = p1 = p2 = 0.0
    if model_name == "SIMPLE_PINHOLE":
        fx = fy = params[0]
        cx, cy = params[1], params[2]
    elif model_name == "PINHOLE":
        fx, fy, cx, cy = params[0], params[1], params[2], params[3]
    elif model_name == "SIMPLE_RADIAL":
        fx = fy = params[0]
        cx, cy, k1 = params[1], params[2], params[3]
    elif model_name == "RADIAL":
        fx = fy = params[0]
        cx, cy, k1, k2 = params[1], params[2], params[3], params[4]
    elif model_name == "OPENCV":
        fx, fy, cx, cy, k1, k2, p1, p2 = params[:8]
    else:
        raise ValueError(f"Unsupported COLMAP camera model for Nerfstudio export: {model_name}")
    return {
        "camera_model": "OPENCV",
        "source_colmap_camera_model": model_name,
        "w": w,
        "h": h,
        "fl_x": fx,
        "fl_y": fy,
        "cx": cx,
        "cy": cy,
        "k1": k1,
        "k2": k2,
        "p1": p1,
        "p2": p2,
    }


def write_sparse_points_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> int:
    """Write binary little-endian XYZ+RGB point cloud PLY for Nerfstudio Splatfacto init."""
    xyz = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    rgb = np.asarray(rgb, dtype=np.uint8).reshape(-1, 3)
    if xyz.shape[0] != rgb.shape[0] or xyz.shape[0] == 0:
        raise ValueError(f"Invalid sparse point cloud shapes: xyz={xyz.shape}, rgb={rgb.shape}")
    if not np.isfinite(xyz).all():
        raise ValueError("Sparse point cloud contains non-finite XYZ coordinates")

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {xyz.shape[0]}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(header)
        for i in range(xyz.shape[0]):
            f.write(
                struct.pack(
                    "<fffBBB",
                    float(xyz[i, 0]),
                    float(xyz[i, 1]),
                    float(xyz[i, 2]),
                    int(rgb[i, 0]),
                    int(rgb[i, 1]),
                    int(rgb[i, 2]),
                )
            )
    return int(xyz.shape[0])


def export_colmap_to_nerfstudio(
    reconstruction: Any,
    images_dir: Path,
    output_dir: Path,
    *,
    mask_dir: Path | None = None,
    require_masks: bool = False,
    total_input_images: int | None = None,
    min_registration_ratio: float = 0.85,
    min_points3d: int = 50,
    eval_every_n: int = 8,
    secondary_component_images: int = 0,
    max_secondary_component_fraction: float = 0.10,
) -> dict[str, Any]:
    """Export a PyCOLMAP Reconstruction to Nerfstudio `transforms.json`, `sparse_pc.ply`, and `sfm_poses_opencv.json`."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = Path(images_dir).resolve()

    reg_images = sorted(
        (im for im in reconstruction.images.values() if im.has_pose),
        key=lambda im: im.name,
    )
    if not reg_images:
        raise ValueError("COLMAP reconstruction has 0 registered images")

    n_total = (
        int(total_input_images) if total_input_images is not None else len(reconstruction.images)
    )
    reg_ratio = float(len(reg_images)) / float(max(1, n_total))
    if reg_ratio < float(min_registration_ratio):
        raise ValueError(
            f"SfM registration ratio too low: {len(reg_images)}/{n_total} ({reg_ratio:.3f}) < {min_registration_ratio}"
        )
    sec_frac = float(secondary_component_images) / float(max(1, n_total))
    if sec_frac > float(max_secondary_component_fraction):
        raise ValueError(
            f"Fragmented SfM components detected: secondary={secondary_component_images}/{n_total} ({sec_frac:.3f})"
        )

    pts_xyz = []
    pts_rgb = []
    reproj_errors = []
    for p3d in reconstruction.points3D.values():
        xyz = np.asarray(p3d.xyz, dtype=np.float64)
        if not np.isfinite(xyz).all():
            continue
        pts_xyz.append(xyz)
        color = getattr(p3d, "color", [128, 128, 128])
        pts_rgb.append([int(c) for c in color[:3]])
        err = getattr(p3d, "error", None)
        if err is not None and np.isfinite(err):
            reproj_errors.append(float(err))

    if len(pts_xyz) < int(min_points3d):
        raise ValueError(
            f"Too few valid 3D sparse points ({len(pts_xyz)} < {min_points3d}); "
            "refusing to allow silent random 3DGS initialization."
        )

    ply_path = output_dir / "sparse_pc.ply"
    n_written = write_sparse_points_ply(
        ply_path,
        np.asarray(pts_xyz, dtype=np.float32),
        np.asarray(pts_rgb, dtype=np.uint8),
    )

    ns_frames = []
    opencv_poses = []
    eval_indices = []
    for idx, im in enumerate(reg_images):
        cam = reconstruction.cameras[im.camera_id]
        intr = _camera_intrinsics_dict(cam)
        pose_obj = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        R_cw = np.asarray(pose_obj.rotation.matrix(), dtype=np.float64)
        t_cw = np.asarray(pose_obj.translation, dtype=np.float64)
        c2w_cv = colmap_w2c_to_opencv_c2w(R_cw, t_cw)
        c2w_gl = opencv_c2w_to_nerfstudio_opengl_c2w(c2w_cv)

        img_path = images_dir / im.name
        if not img_path.is_file():
            raise FileNotFoundError(f"Registered image missing on disk: {img_path}")

        frame_entry: dict[str, Any] = {
            "file_path": str(img_path),
            "colmap_im_id": int(im.image_id),
            "image_name": str(im.name),
            "transform_matrix": c2w_gl.tolist(),
            **intr,
        }

        if mask_dir is not None or require_masks:
            if mask_dir is None:
                raise ValueError("require_masks=True but mask_dir is None")
            mdir = Path(mask_dir).resolve()
            stem = Path(im.name).stem
            candidates = [mdir / f"{stem}.png", mdir / f"{im.name}.png", mdir / im.name]
            found = next((c for c in candidates if c.is_file()), None)
            if found is None:
                raise FileNotFoundError(f"Missing required training mask for {im.name} in {mdir}")
            frame_entry["mask_path"] = str(found)

        ns_frames.append(frame_entry)
        opencv_poses.append(
            {
                "image_name": str(im.name),
                "colmap_im_id": int(im.image_id),
                "c2w_opencv": c2w_cv.tolist(),
                "intrinsics": intr,
            }
        )
        if eval_every_n > 0 and (idx % int(eval_every_n) == 0):
            eval_indices.append(idx)

    transforms = {
        "schema_version": 1,
        "camera_convention": "nerfstudio_opengl_c2w",
        "source_convention": "colmap_opencv_w2c",
        "ply_file_path": "sparse_pc.ply",
        "sparse_points_count": n_written,
        "applied_transform_to_robot_base": False,
        "scale_calibrated": False,
        "hardware_verified": False,
        "eval_frame_indices": eval_indices,
        "frames": ns_frames,
    }
    transforms_path = output_dir / "transforms.json"
    transforms_path.write_text(json.dumps(transforms, indent=2), encoding="utf-8")

    opencv_path = output_dir / "sfm_poses_opencv.json"
    opencv_path.write_text(
        json.dumps(
            {
                "convention": "opencv_c2w_x_right_y_down_z_forward",
                "scale_calibrated": False,
                "hardware_verified": False,
                "poses": opencv_poses,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    report = {
        "status": "OK",
        "total_input_images": n_total,
        "registered_images": len(reg_images),
        "registration_ratio": reg_ratio,
        "secondary_component_images": int(secondary_component_images),
        "sparse_points_count": n_written,
        "mean_point3d_reproj_error_px": float(np.mean(reproj_errors)) if reproj_errors else None,
        "eval_frame_count": len(eval_indices),
        "transforms_json": str(transforms_path),
        "sparse_pc_ply": str(ply_path),
        "sfm_poses_opencv_json": str(opencv_path),
        "hardware_verified": False,
    }
    (output_dir / "sfm_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_pycolmap_sparse_sfm(
    images_dir: Path,
    output_dir: Path,
    *,
    sfm_mask_dir: Path | None = None,
    gs_mask_dir: Path | None = None,
    camera_model: str = "OPENCV",
    single_camera: bool = True,
    matcher: str = "exhaustive",
    use_gpu: bool = False,
    min_registration_ratio: float = 0.85,
) -> dict[str, Any]:
    """Run official PyCOLMAP sparse SfM (CPU-first by default) and export Nerfstudio inputs."""
    import pycolmap

    images_dir = Path(images_dir).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    db_path = output_dir / "colmap.db"
    if db_path.exists():
        db_path.unlink()
    sparse_dir = output_dir / "sparse"
    sparse_dir.mkdir(parents=True, exist_ok=True)

    image_files = sorted(
        p for p in images_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")
    )
    if len(image_files) < 3:
        raise ValueError(f"Need >= 3 images for SfM, found {len(image_files)} in {images_dir}")

    reader_opts = pycolmap.ImageReaderOptions()
    if hasattr(reader_opts, "camera_model"):
        reader_opts.camera_model = str(camera_model)
    if sfm_mask_dir is not None:
        reader_opts.mask_path = str(Path(sfm_mask_dir).resolve())

    feat_opts = pycolmap.FeatureExtractionOptions()
    if hasattr(feat_opts, "use_gpu"):
        feat_opts.use_gpu = bool(use_gpu)
    device = pycolmap.Device.cuda if use_gpu else pycolmap.Device.cpu

    cam_mode = pycolmap.CameraMode.SINGLE if single_camera else pycolmap.CameraMode.AUTO
    pycolmap.extract_features(
        database_path=str(db_path),
        image_path=str(images_dir),
        camera_mode=cam_mode,
        reader_options=reader_opts,
        extraction_options=feat_opts,
        device=device,
    )

    match_opts = pycolmap.FeatureMatchingOptions()
    if hasattr(match_opts, "use_gpu"):
        match_opts.use_gpu = bool(use_gpu)
    if matcher == "exhaustive":
        pycolmap.match_exhaustive(
            database_path=str(db_path), matching_options=match_opts, device=device
        )
    elif matcher == "sequential":
        pycolmap.match_sequential(
            database_path=str(db_path), matching_options=match_opts, device=device
        )
    else:
        raise ValueError(f"Unsupported matcher={matcher!r}")

    reconstructions = pycolmap.incremental_mapping(
        database_path=str(db_path),
        image_path=str(images_dir),
        output_path=str(sparse_dir),
    )
    if not reconstructions:
        raise RuntimeError("PyCOLMAP incremental_mapping produced 0 reconstructions")

    ranked = sorted(reconstructions.values(), key=lambda r: r.num_reg_images(), reverse=True)
    best = ranked[0]
    secondary_imgs = sum(r.num_reg_images() for r in ranked[1:])

    return export_colmap_to_nerfstudio(
        best,
        images_dir=images_dir,
        output_dir=output_dir / "nerfstudio",
        mask_dir=gs_mask_dir,
        require_masks=gs_mask_dir is not None,
        total_input_images=len(image_files),
        min_registration_ratio=min_registration_ratio,
        secondary_component_images=secondary_imgs,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run PyCOLMAP sparse SfM and export Nerfstudio inputs."
    )
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--sfm-mask-dir", default=None, help="Binary mask dir to exclude moving objects from SIFT"
    )
    parser.add_argument(
        "--gs-mask-dir", default=None, help="Binary mask dir for Splatfacto training mask_path"
    )
    parser.add_argument("--camera-model", default="OPENCV")
    parser.add_argument("--matcher", default="exhaustive", choices=["exhaustive", "sequential"])
    parser.add_argument(
        "--use-gpu",
        action="store_true",
        help="Enable CUDA SIFT (off by default to protect GPU jobs)",
    )
    parser.add_argument("--min-registration-ratio", type=float, default=0.85)
    args = parser.parse_args()

    report = run_pycolmap_sparse_sfm(
        Path(args.images_dir),
        Path(args.output_dir),
        sfm_mask_dir=Path(args.sfm_mask_dir) if args.sfm_mask_dir else None,
        gs_mask_dir=Path(args.gs_mask_dir) if args.gs_mask_dir else None,
        camera_model=args.camera_model,
        matcher=args.matcher,
        use_gpu=args.use_gpu,
        min_registration_ratio=args.min_registration_ratio,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
