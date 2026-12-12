"""Offline CPU-only unit tests for ingest_phone_video.py and run_pycolmap_sfm.py."""

from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import struct

import av
import cv2
import numpy as np
import pycolmap
import pytest

from nero_vla_tools.geometry.ingest_phone_video import ingest_video
from nero_vla_tools.geometry.run_pycolmap_sfm import (
    colmap_w2c_to_opencv_c2w,
    export_colmap_to_nerfstudio,
    nerfstudio_opengl_c2w_to_opencv_c2w,
    opencv_c2w_to_nerfstudio_opengl_c2w,
)


def write_image(path, image):
    """Write fixtures without OpenCV's platform-specific filename handling."""
    ok, encoded = cv2.imencode(Path(path).suffix, image)
    assert ok
    Path(path).write_bytes(encoded.tobytes())


def _write_synthetic_vfr_mp4(path: Path, pts_ms: list[int], sharp_flags: list[bool]) -> None:
    container = av.open(str(path), mode="w")
    stream = container.add_stream("mpeg4", rate=1000)
    stream.time_base = Fraction(1, 1000)
    stream.width, stream.height = 160, 120
    stream.pix_fmt = "yuv420p"

    # Build a crisp checkerboard pattern vs blurred version
    yy, xx = np.meshgrid(np.arange(120), np.arange(160), indexing="ij")
    sharp_img = (((xx // 10) + (yy // 10)) % 2 * 220 + 20).astype(np.uint8)
    sharp_rgb = np.stack([sharp_img, sharp_img, sharp_img], axis=-1)
    blur_rgb = cv2.GaussianBlur(sharp_rgb, (21, 21), 6.0)

    for p_ms, is_sharp in zip(pts_ms, sharp_flags):
        img = sharp_rgb if is_sharp else blur_rgb
        frame = av.VideoFrame.from_ndarray(img, format="rgb24")
        frame.pts = int(p_ms)
        for pkt in stream.encode(frame):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()


def test_vfr_exact_pts_and_sharpness_selection(tmp_path: Path):
    mp4 = tmp_path / "vfr_phone.mp4"
    pts_ms = [0, 33, 117, 150, 290, 323, 500, 540]
    sharp = [False, True, False, True, False, True, False, True]
    _write_synthetic_vfr_mp4(mp4, pts_ms, sharp)

    out_dir = tmp_path / "ingested"
    manifest = ingest_video(mp4, out_dir, role="clean_plate", target_frames=4, min_sharpness=50.0)
    assert manifest["is_variable_frame_rate"] is True
    assert manifest["selected_frame_count"] == 4
    assert manifest["hardware_verified"] is False
    selected_pts = [round(f["pts_seconds"] * 1000.0) for f in manifest["frames"]]
    # Must pick the sharp frames with exact non-uniform PTS!
    assert selected_pts == [33, 150, 323, 540]

    # Mask validation: wrong shape must fail loudly
    bad_mask_dir = tmp_path / "bad_masks"
    bad_mask_dir.mkdir()
    for f in manifest["frames"]:
        write_image(bad_mask_dir / f["filename"], np.full((60, 80), 255, dtype=np.uint8))
    with pytest.raises(ValueError, match="shape"):
        ingest_video(
            mp4,
            tmp_path / "ingested_bad",
            role="clean_plate",
            target_frames=4,
            mask_dir=bad_mask_dir,
        )


def test_opencv_to_nerfstudio_opengl_axis_convention():
    # Arbitrary valid SO(3) rotation + translation
    ang = 0.42
    R_cw = np.array(
        [
            [np.cos(ang), 0.0, np.sin(ang)],
            [0.0, 1.0, 0.0],
            [-np.sin(ang), 0.0, np.cos(ang)],
        ],
        dtype=np.float64,
    )
    t_cw = np.array([0.2, -0.1, 1.5], dtype=np.float64)
    c2w_cv = colmap_w2c_to_opencv_c2w(R_cw, t_cw)
    c2w_gl = opencv_c2w_to_nerfstudio_opengl_c2w(c2w_cv)

    # Round-trip must be exact
    assert np.allclose(nerfstudio_opengl_c2w_to_opencv_c2w(c2w_gl), c2w_cv, atol=1e-12)
    assert abs(np.linalg.det(c2w_gl[:3, :3]) - 1.0) < 1e-12

    # A 3D world point in front of OpenCV camera (+Z_cv=2.0, +Y_cv=0.3 down, +X_cv=0.1 right)
    p_cam_cv = np.array([0.1, 0.3, 2.0, 1.0])
    p_world = c2w_cv @ p_cam_cv
    p_cam_gl = np.linalg.inv(c2w_gl) @ p_world
    assert np.allclose(p_cam_gl[:3], [0.1, -0.3, -2.0], atol=1e-12)


def test_export_colmap_to_nerfstudio_and_gates(tmp_path: Path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    mask_dir = tmp_path / "masks"
    mask_dir.mkdir()

    rec = pycolmap.Reconstruction()
    cam = pycolmap.Camera(
        model="OPENCV",
        width=640,
        height=480,
        params=[600.0, 602.0, 320.0, 240.0, -0.1, 0.02, 0.0, 0.0],
        camera_id=1,
    )
    rec.add_camera_with_trivial_rig(cam)

    for i in range(6):
        name = f"frame_{i:05d}.png"
        write_image(images_dir / name, np.full((480, 640, 3), 100, dtype=np.uint8))
        write_image(mask_dir / name, np.full((480, 640), 255, dtype=np.uint8))
        pose = pycolmap.Rigid3d(pycolmap.Rotation3d(np.eye(3)), np.array([0.1 * i, 0.0, 1.0]))
        im = pycolmap.Image(image_id=i + 1, name=name, camera_id=1)
        rec.add_image_with_trivial_frame(im, cam_from_world=pose)

    rng = np.random.default_rng(7)
    for k in range(60):
        rec.add_point3D(
            rng.uniform(-0.5, 0.5, size=3),
            pycolmap.Track(),
            np.array([200, 100, 50], dtype=np.uint8),
        )

    out_dir = tmp_path / "ns_out"
    report = export_colmap_to_nerfstudio(
        rec,
        images_dir=images_dir,
        output_dir=out_dir,
        mask_dir=mask_dir,
        require_masks=True,
        total_input_images=6,
        min_registration_ratio=0.85,
        min_points3d=50,
        eval_every_n=3,
    )
    assert report["status"] == "OK"
    assert report["sparse_points_count"] == 60
    assert report["eval_frame_count"] == 2
    assert report["hardware_verified"] is False

    tf = json.loads((out_dir / "transforms.json").read_text(encoding="utf-8"))
    assert tf["camera_convention"] == "nerfstudio_opengl_c2w"
    assert tf["ply_file_path"] == "sparse_pc.ply"
    assert len(tf["frames"]) == 6
    assert all("mask_path" in fr for fr in tf["frames"])

    # Verify sparse_pc.ply binary payload has exact 60 vertices
    raw = (out_dir / "sparse_pc.ply").read_bytes()
    header_end = raw.index(b"end_header\n") + len(b"end_header\n")
    payload = raw[header_end:]
    assert len(payload) == 60 * struct.calcsize("<fffBBB")

    # Registration ratio gate must reject low registration
    with pytest.raises(ValueError, match="registration ratio"):
        export_colmap_to_nerfstudio(
            rec, images_dir=images_dir, output_dir=tmp_path / "fail_reg", total_input_images=20
        )

    # Fragmented component gate must reject large secondary component
    with pytest.raises(ValueError, match="Fragmented SfM"):
        export_colmap_to_nerfstudio(
            rec,
            images_dir=images_dir,
            output_dir=tmp_path / "fail_frag",
            total_input_images=6,
            secondary_component_images=2,
        )
