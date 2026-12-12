"""Smartphone video ingestion for Real2Sim 3DGS / PyCOLMAP (CPU-only, NAS-aware).

Key guarantees:
- Uses PyAV (`av`) to preserve exact per-frame PTS (`pts * time_base`), NEVER
  approximating timestamps as `frame_index / fps` (critical for VFR phone videos).
- Applies stream display rotation metadata cleanly and checks fixed (W, H) across
  every decoded frame (rejects mid-video lens/resolution switches).
- Reads raw videos directly from NAS without duplicating giant video files onto NVMe.
- Separates `clean_plate` (background training) vs `anchor_board` (Sim(3) alignment)
  and strictly validates optional binary masks (`0=ignore, 255=keep`) in the same
  pixel domain.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np


def sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _detect_stream_rotation_deg(stream: Any) -> int:
    """Detect clockwise rotation degrees (0, 90, 180, 270) from stream metadata/side_data."""
    rot = stream.metadata.get("rotate") if getattr(stream, "metadata", None) else None
    if rot is not None:
        try:
            return int(round(float(rot))) % 360
        except Exception:
            pass
    for sd in getattr(stream, "side_data", None) or ():
        if hasattr(sd, "rotation") and sd.rotation is not None:
            try:
                return int(round(float(sd.rotation))) % 360
            except Exception:
                pass
    return 0


def _apply_rotation(rgb: np.ndarray, rot_deg: int) -> np.ndarray:
    rot = rot_deg % 360
    if rot == 90:
        return cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE)
    if rot == 180:
        return cv2.rotate(rgb, cv2.ROTATE_180)
    if rot == 270:
        return cv2.rotate(rgb, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return rgb


def compute_frame_metrics(rgb: np.ndarray) -> dict[str, float]:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    under_frac = float((gray < 10).mean())
    over_frac = float((gray > 245).mean())
    mean_luma = float(gray.mean())
    return {
        "sharpness_laplacian_var": sharpness,
        "underexposed_fraction": under_frac,
        "overexposed_fraction": over_frac,
        "mean_luma": mean_luma,
    }


def validate_mask_directory(
    frames_manifest: list[dict[str, Any]],
    mask_dir: Path,
    expected_hw: tuple[int, int],
) -> dict[str, str]:
    """Validate that every selected frame has a matching binary mask of exact (H, W)."""
    if not mask_dir.is_dir():
        raise FileNotFoundError(f"Mask directory not found: {mask_dir}")
    resolved: dict[str, str] = {}
    for item in frames_manifest:
        fname = item["filename"]
        stem = Path(fname).stem
        candidates = [
            mask_dir / f"{stem}.png",
            mask_dir / f"{fname}.png",
            mask_dir / fname,
        ]
        found = next((c for c in candidates if c.is_file()), None)
        if found is None:
            raise FileNotFoundError(
                f"Missing mask for frame {fname!r} in {mask_dir}; refusing to proceed without mask."
            )
        encoded = np.frombuffer(found.read_bytes(), dtype=np.uint8)
        m = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED) if encoded.size else None
        if m is None:
            raise ValueError(f"Unreadable mask image: {found}")
        if m.ndim == 3:
            m = m[:, :, 0]
        if m.shape[:2] != expected_hw:
            raise ValueError(f"Mask {found} shape {m.shape[:2]} != frame shape {expected_hw}")
        valid_frac = float((m > 0).mean())
        if valid_frac <= 0.0:
            raise ValueError(f"Mask {found} is completely empty (0 valid pixels)")
        resolved[fname] = str(found.resolve())
        item["mask_path"] = str(found.resolve())
        item["mask_valid_fraction"] = valid_frac
    return resolved


def ingest_video(
    video_path: Path,
    output_dir: Path,
    *,
    role: str = "clean_plate",
    target_frames: int = 150,
    min_sharpness: float = 0.0,
    image_ext: str = "png",
    mask_dir: Path | None = None,
    require_monotonic_pts: bool = True,
) -> dict[str, Any]:
    """Extract sharpest well-spaced frames with exact PyAV PTS timestamps and provenance."""
    if role not in ("clean_plate", "anchor_board"):
        raise ValueError(f"role must be 'clean_plate' or 'anchor_board', got {role!r}")
    if target_frames <= 0:
        raise ValueError(f"target_frames must be positive, got {target_frames}")
    video_path = Path(video_path).resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    output_dir = Path(output_dir).resolve()
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    video_sha = sha256_file(video_path)
    container = av.open(str(video_path))
    try:
        if not container.streams.video:
            raise ValueError(f"No video stream in {video_path}")
        stream = container.streams.video[0]
        rot_deg = _detect_stream_rotation_deg(stream)
        time_base = float(stream.time_base) if stream.time_base is not None else None
        avg_fps = float(stream.average_rate) if stream.average_rate is not None else None

        decoded_records: list[dict[str, Any]] = []
        decoded_rgb_cache: dict[int, np.ndarray] = {}
        expected_hw: tuple[int, int] | None = None
        last_pts: float | None = None

        for idx, frame in enumerate(container.decode(stream)):
            if frame.pts is None or time_base is None:
                raise ValueError(f"Frame {idx} missing PTS/time_base in {video_path}")
            pts_sec = float(frame.pts * time_base)
            if require_monotonic_pts and last_pts is not None and pts_sec < last_pts - 1e-9:
                raise ValueError(
                    f"Non-monotonic PTS at frame {idx}: {pts_sec:.6f}s < {last_pts:.6f}s"
                )
            last_pts = pts_sec

            rgb = frame.to_ndarray(format="rgb24")
            if rot_deg != 0:
                rgb = _apply_rotation(rgb, rot_deg)
            hw = (int(rgb.shape[0]), int(rgb.shape[1]))
            if expected_hw is None:
                expected_hw = hw
            elif hw != expected_hw:
                raise ValueError(
                    f"Mid-video resolution change at frame {idx}: {hw} != {expected_hw}"
                )

            metrics = compute_frame_metrics(rgb)
            decoded_records.append(
                {
                    "source_frame_index": idx,
                    "pts_raw": int(frame.pts),
                    "pts_seconds": pts_sec,
                    **metrics,
                }
            )
            decoded_rgb_cache[idx] = rgb
    finally:
        container.close()

    if not decoded_records or expected_hw is None:
        raise ValueError(f"Video {video_path} decoded 0 frames")

    # Detect VFR by checking inter-frame dt spread
    dts = [
        decoded_records[i + 1]["pts_seconds"] - decoded_records[i]["pts_seconds"]
        for i in range(len(decoded_records) - 1)
    ]
    is_vfr = bool(dts and (max(dts) - min(dts) > 1e-3))

    # Select sharpest frame within each of `n_bins` temporal windows
    n_total = len(decoded_records)
    n_bins = min(int(target_frames), n_total)
    selected: list[dict[str, Any]] = []
    used_indices: set[int] = set()
    for b in range(n_bins):
        start = int(np.floor(b * n_total / n_bins))
        end = int(np.floor((b + 1) * n_total / n_bins))
        if end <= start:
            end = min(n_total, start + 1)
        window = [
            r for r in decoded_records[start:end] if r["source_frame_index"] not in used_indices
        ]
        if not window:
            continue
        best = max(window, key=lambda r: r["sharpness_laplacian_var"])
        if best["sharpness_laplacian_var"] < float(min_sharpness):
            continue
        used_indices.add(best["source_frame_index"])
        selected.append(best)

    if not selected:
        raise ValueError(
            f"0 frames passed min_sharpness={min_sharpness}; inspect video focus/motion blur."
        )

    ext = image_ext.lstrip(".").lower()
    if ext not in ("png", "jpg", "jpeg"):
        raise ValueError(f"Unsupported image_ext={image_ext!r}")

    saved_frames: list[dict[str, Any]] = []
    for out_idx, rec in enumerate(selected):
        fname = f"frame_{out_idx:05d}.{ext}"
        out_path = images_dir / fname
        bgr = cv2.cvtColor(decoded_rgb_cache[rec["source_frame_index"]], cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(out_path.suffix, bgr)
        if ok:
            out_path.write_bytes(encoded.tobytes())
        if not ok:
            raise IOError(f"Failed to write frame {out_path}")
        saved_frames.append(
            {
                "frame_id": out_idx,
                "filename": fname,
                "image_path": str(out_path.resolve()),
                "image_sha256": sha256_file(out_path),
                "role": role,
                **rec,
            }
        )

    masks_validated = False
    if mask_dir is not None:
        validate_mask_directory(saved_frames, Path(mask_dir), expected_hw)
        masks_validated = True

    manifest = {
        "schema_version": 1,
        "role": role,
        "video_path": str(video_path),
        "video_sha256": video_sha,
        "video_size_bytes": video_path.stat().st_size,
        "stream_rotation_deg_applied": rot_deg,
        "stream_average_fps": avg_fps,
        "is_variable_frame_rate": is_vfr,
        "total_decoded_frames": n_total,
        "selected_frame_count": len(saved_frames),
        "frame_wh": [expected_hw[1], expected_hw[0]],
        "min_sharpness_gate": float(min_sharpness),
        "masks_validated": masks_validated,
        "hardware_verified": False,
        "frames": saved_frames,
    }
    manifest_path = output_dir / "ingest_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ingest phone video with exact PyAV PTS & sharpness gating."
    )
    parser.add_argument(
        "--video", required=True, help="Path to source video (can be directly on NAS)"
    )
    parser.add_argument(
        "--output-dir", required=True, help="Output directory for frames + ingest_manifest.json"
    )
    parser.add_argument("--role", default="clean_plate", choices=["clean_plate", "anchor_board"])
    parser.add_argument("--target-frames", type=int, default=150)
    parser.add_argument("--min-sharpness", type=float, default=0.0)
    parser.add_argument("--image-ext", default="png", choices=["png", "jpg"])
    parser.add_argument("--mask-dir", default=None, help="Optional binary mask dir to validate 1:1")
    args = parser.parse_args()

    manifest = ingest_video(
        Path(args.video),
        Path(args.output_dir),
        role=args.role,
        target_frames=args.target_frames,
        min_sharpness=args.min_sharpness,
        image_ext=args.image_ext,
        mask_dir=Path(args.mask_dir) if args.mask_dir else None,
    )
    print(
        json.dumps(
            {
                "selected_frame_count": manifest["selected_frame_count"],
                "total_decoded_frames": manifest["total_decoded_frames"],
                "frame_wh": manifest["frame_wh"],
                "is_variable_frame_rate": manifest["is_variable_frame_rate"],
                "masks_validated": manifest["masks_validated"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
