"""Generate Nerfstudio/Splatfacto scene masks for anchor-board and clean-plate frames.

Pure CPU; OpenCV is used only when available for image I/O/chessboard detection.
The mask math is numpy-only and a detector can be injected for tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    cv2 = None


class MaskGenerationError(ValueError):
    def __init__(self, code, message, missed=None):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.missed = list(missed or [])


class MaskContractError(MaskGenerationError):
    pass


def _sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _shape_hw(image_shape):
    if isinstance(image_shape, np.ndarray):
        image_shape = image_shape.shape
    if len(image_shape) < 2:
        raise MaskGenerationError("BAD_IMAGE_SHAPE", f"invalid image shape {image_shape}")
    h, w = int(image_shape[0]), int(image_shape[1])
    if h <= 0 or w <= 0:
        raise MaskGenerationError("BAD_IMAGE_SHAPE", f"invalid image shape {image_shape}")
    return h, w


def convex_hull(points):
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise MaskGenerationError("BAD_CORNERS", "corners must be (N,2)")
    if not np.isfinite(pts).all():
        raise MaskGenerationError("BAD_CORNERS", "corners contain NaN/Inf")
    pts = np.unique(pts, axis=0)
    if len(pts) < 3:
        raise MaskGenerationError("BAD_CORNERS", "at least three distinct corners are required")
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)
    if len(hull) < 3:
        raise MaskGenerationError("DEGENERATE_CORNERS", "convex hull has fewer than 3 vertices")
    return hull


def _line_through(p, q):
    a = float(p[1] - q[1])
    b = float(q[0] - p[0])
    c = float(p[0] * q[1] - q[0] * p[1])
    return np.array([a, b, c], dtype=np.float64)


def _line_intersection(l1, l2):
    a1, b1, c1 = l1
    a2, b2, c2 = l2
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-12:
        raise MaskGenerationError("DEGENERATE_CORNERS", "parallel polygon edges")
    x = (b1 * c2 - b2 * c1) / det
    y = (c1 * a2 - c2 * a1) / det
    return np.array([x, y], dtype=np.float64)


def expand_convex_polygon(polygon, margin_px):
    """Offset a convex CCW polygon outward by margin_px (edge normals)."""
    poly = np.asarray(polygon, dtype=np.float64)
    if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3:
        raise MaskGenerationError("BAD_CORNERS", "polygon must be (N>=3,2)")
    margin = float(margin_px)
    if not math.isfinite(margin) or margin < 0:
        raise MaskGenerationError("BAD_MARGIN", "margin_px must be finite and >= 0")
    if margin == 0:
        return poly.copy()
    lines = []
    n = len(poly)
    for i in range(n):
        p = poly[i]
        q = poly[(i + 1) % n]
        edge = q - p
        norm = float(np.hypot(edge[0], edge[1]))
        if norm < 1e-12:
            raise MaskGenerationError("DEGENERATE_CORNERS", "zero-length polygon edge")
        out = np.array([edge[1], -edge[0]], dtype=np.float64) / norm
        p2 = p + out * margin
        q2 = q + out * margin
        lines.append(_line_through(p2, q2))
    expanded = []
    for i in range(n):
        expanded.append(_line_intersection(lines[i - 1], lines[i]))
    return np.asarray(expanded, dtype=np.float64)


def _fill_polygon(mask, polygon, value):
    h, w = mask.shape
    poly = np.asarray(polygon, dtype=np.float64)
    if len(poly) < 3:
        return
    yc = np.arange(h, dtype=np.float64) + 0.5
    for y in range(h):
        xs = []
        for i in range(len(poly)):
            p = poly[i]
            q = poly[(i + 1) % len(poly)]
            if (p[1] <= yc[y] < q[1]) or (q[1] <= yc[y] < p[1]):
                t = (yc[y] - p[1]) / (q[1] - p[1])
                xs.append(p[0] + t * (q[0] - p[0]))
        if len(xs) < 2:
            continue
        xs.sort()
        for k in range(0, len(xs) - 1, 2):
            x0 = max(0, int(math.ceil(xs[k] - 0.5)))
            x1 = min(w - 1, int(math.floor(xs[k + 1] - 0.5)))
            if x1 >= x0:
                mask[y, x0 : x1 + 1] = value


def generate_anchor_mask(image_shape, corners, margin_px=30):
    """255 outside the expanded chessboard hull, 0 inside it."""
    h, w = _shape_hw(image_shape)
    hull = convex_hull(corners)
    expanded = expand_convex_polygon(hull, margin_px)
    mask = np.full((h, w), 255, dtype=np.uint8)
    _fill_polygon(mask, expanded, 0)
    return mask


def _normalise_polygons(value):
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, list):
        raise MaskGenerationError("BAD_ROI", "ROI polygons must be lists")
    if not value:
        return []
    # single polygon [[x,y], ...] vs list of polygons [[[x,y],...], ...]
    # Avoid np.asarray(value) directly on inhomogeneous lists of polygons (NumPy 2.x raises ValueError).
    first = value[0]
    if (
        isinstance(first, (list, tuple, np.ndarray))
        and len(first) == 2
        and not isinstance(first[0], (list, tuple, np.ndarray))
    ):
        raw_polys = [value]
    else:
        raw_polys = value
    out = []
    for p in raw_polys:
        a = np.asarray(p, dtype=np.float64)
        if a.ndim != 2 or a.shape[1] != 2 or len(a) < 3 or not np.isfinite(a).all():
            raise MaskGenerationError("BAD_ROI", "each ROI polygon must be finite (N>=3,2)")
        out.append(a)
    return out


def _roi_polygons_for_frame(roi, frame_name=None):
    if roi is None:
        return []
    if isinstance(roi, (str, Path)):
        roi = json.loads(Path(roi).read_text(encoding="utf-8"))
    if isinstance(roi, dict):
        polys = []
        if "global" in roi:
            polys.extend(_normalise_polygons(roi["global"]))
        frames = roi.get("frames")
        if isinstance(frames, dict):
            keys = []
            if frame_name is not None:
                keys = [frame_name, Path(frame_name).name, Path(frame_name).stem]
            for key in keys:
                if key in frames:
                    polys.extend(_normalise_polygons(frames[key]))
                    break
        if "polygons" in roi:
            polys.extend(_normalise_polygons(roi["polygons"]))
        return polys
    return _normalise_polygons(roi)


def generate_clean_plate_mask(image_shape, roi=None, frame_name=None):
    """All 255, or 0 in the configured ROI exclusion polygons."""
    h, w = _shape_hw(image_shape)
    mask = np.full((h, w), 255, dtype=np.uint8)
    for poly in _roi_polygons_for_frame(roi, frame_name):
        _fill_polygon(mask, poly, 0)
    return mask


def validate_mask(mask, image_shape=None, min_valid_fraction=0.40):
    """Strict mask contract; returns valid_fraction (fraction of 255)."""
    if not isinstance(mask, np.ndarray):
        raise MaskContractError("BAD_MASK_TYPE", "mask must be a numpy array")
    if mask.dtype != np.uint8:
        raise MaskContractError("BAD_MASK_DTYPE", f"mask dtype {mask.dtype} != uint8")
    if mask.ndim != 2:
        raise MaskContractError("BAD_MASK_SHAPE", f"mask must be single-channel, got {mask.shape}")
    if image_shape is not None:
        h, w = _shape_hw(image_shape)
        if mask.shape != (h, w):
            raise MaskContractError("SHAPE_MISMATCH", f"mask {mask.shape} != image {(h, w)}")
    if not isinstance(min_valid_fraction, (int, float)) or isinstance(min_valid_fraction, bool):
        raise MaskContractError("BAD_MIN_VALID_FRACTION", "min_valid_fraction must be numeric")
    minv = float(min_valid_fraction)
    if not math.isfinite(minv) or minv < 0 or minv > 1:
        raise MaskContractError("BAD_MIN_VALID_FRACTION", "min_valid_fraction must be in [0,1]")
    values = np.unique(mask)
    if any(int(v) not in (0, 255) for v in values):
        raise MaskContractError(
            "NON_BINARY_MASK", f"mask values {values.tolist()} not in {{0,255}}"
        )
    frac = float(np.mean(mask == 255))
    if frac <= 0:
        raise MaskContractError("EMPTY_MASK", "mask has no valid pixels (all zero)")
    if frac < minv:
        raise MaskContractError(
            "VALID_FRACTION_TOO_LOW", f"valid_fraction {frac:.6f} < min_valid_fraction {minv:.6f}"
        )
    return frac


def detect_chessboard_corners(image, cols=11, rows=8, detector=None):
    """Use injected detector, else cv2.findChessboardCornersSB; None if missed."""
    if detector is not None:
        corners = detector(image, int(cols), int(rows))
        if corners is None:
            return None
        c = np.asarray(corners, dtype=np.float64)
        if c.ndim == 3 and c.shape[-1] == 2:
            c = c.reshape(-1, 2)
        if c.ndim != 2 or c.shape[1] != 2 or not np.isfinite(c).all():
            raise MaskGenerationError("BAD_CORNERS", "detector returned invalid corners")
        return c
    if cv2 is None:
        raise MaskGenerationError(
            "CV2_UNAVAILABLE",
            "OpenCV is unavailable; install cv2 or inject a detector for anchor_board",
        )
    flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    found, corners = cv2.findChessboardCornersSB(image, (int(cols), int(rows)), flags=flags)
    if not found:
        return None
    return np.asarray(corners, dtype=np.float64).reshape(-1, 2)


def _read_image(path):
    if cv2 is None:
        raise MaskGenerationError("CV2_UNAVAILABLE", "OpenCV is required to read source images")
    # OpenCV's filename API is not Unicode-safe on all Windows builds.
    try:
        encoded = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
        img = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
    except OSError as exc:
        raise MaskGenerationError("IMAGE_READ_FAILED", f"cannot read image {path}") from exc
    if img is None:
        raise MaskGenerationError("IMAGE_READ_FAILED", f"cannot read image {path}")
    return img


def _write_mask(path, mask):
    if cv2 is None:
        raise MaskGenerationError("CV2_UNAVAILABLE", "OpenCV is required to write mask PNGs")
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", mask)
    if not ok:
        raise MaskGenerationError("MASK_WRITE_FAILED", f"cannot write mask {path}")
    try:
        path.write_bytes(encoded.tobytes())
    except OSError as exc:
        raise MaskGenerationError("MASK_WRITE_FAILED", f"cannot write mask {path}") from exc


def _list_images(images_dir):
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    return sorted(
        p for p in Path(images_dir).rglob("*") if p.is_file() and p.suffix.lower() in exts
    )


def process_images(
    images_dir,
    output_dir,
    *,
    mode,
    manifest_path=None,
    cols=11,
    rows=8,
    margin_px=30,
    roi=None,
    require_board=False,
    min_valid_fraction=0.40,
    detector=None,
):
    if mode not in ("anchor_board", "clean_plate"):
        raise MaskGenerationError("BAD_MODE", "mode must be anchor_board or clean_plate")
    images_dir = Path(images_dir)
    output_dir = Path(output_dir)
    if not images_dir.is_dir():
        raise MaskGenerationError("IMAGES_DIR_MISSING", f"{images_dir} is not a directory")
    images = _list_images(images_dir)
    if not images:
        raise MaskGenerationError("NO_IMAGES", f"no image files under {images_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(manifest_path) if manifest_path else output_dir / "manifest.json"
    frames = []
    missed = []
    fracs = []
    for image_path in images:
        rel = image_path.relative_to(images_dir)
        image = _read_image(image_path)
        h, w = image.shape[:2]
        board_detected = None
        if mode == "anchor_board":
            corners = detect_chessboard_corners(image, cols, rows, detector=detector)
            if corners is None:
                missed.append(str(rel))
                if require_board:
                    raise MaskGenerationError(
                        "BOARD_NOT_FOUND",
                        f"chessboard not found in required anchor frame {rel}",
                        missed=[str(rel)],
                    )
                continue
            mask = generate_anchor_mask((h, w), corners, margin_px)
            board_detected = True
        else:
            mask = generate_clean_plate_mask((h, w), roi=roi, frame_name=rel.name)
        frac = validate_mask(mask, (h, w), min_valid_fraction)
        fracs.append(frac)
        mask_rel = rel.with_name(f"{rel.stem}_mask.png")
        mask_path = output_dir / mask_rel
        _write_mask(mask_path, mask)
        frames.append(
            {
                "source_relative_path": str(rel),
                "mask_relative_path": str(mask_rel),
                "height": h,
                "width": w,
                "source_sha256": _sha256_file(image_path),
                "mask_sha256": _sha256_file(mask_path),
                "valid_fraction": frac,
                "board_detected": board_detected,
            }
        )
    if not frames:
        raise MaskGenerationError("NO_VALID_MASKS", "all frames were missed/rejected")
    arr = np.asarray(fracs)
    manifest = {
        "format": 1,
        "mode": mode,
        "hardware_verified": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "images_dir": str(images_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "min_valid_fraction": float(min_valid_fraction),
        "require_board": bool(require_board),
        "cols": int(cols),
        "rows": int(rows),
        "margin_px": float(margin_px),
        "frame_count": len(images),
        "processed_count": len(frames),
        "missed": missed,
        "valid_fraction": {
            "min": float(arr.min()),
            "median": float(np.median(arr)),
            "mean": float(arr.mean()),
            "max": float(arr.max()),
        },
        "frames": frames,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True, choices=("anchor_board", "clean_plate"))
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--manifest")
    ap.add_argument("--cols", type=int, default=11)
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--margin-px", type=float, default=30)
    ap.add_argument("--roi", help="JSON ROI config for clean_plate")
    ap.add_argument("--require-board", action="store_true")
    ap.add_argument("--min-valid-fraction", type=float, default=0.40)
    args = ap.parse_args(argv)
    try:
        roi = None
        if args.roi:
            roi = json.loads(Path(args.roi).read_text(encoding="utf-8"))
        manifest = process_images(
            args.images_dir,
            args.output_dir,
            mode=args.mode,
            manifest_path=args.manifest,
            cols=args.cols,
            rows=args.rows,
            margin_px=args.margin_px,
            roi=roi,
            require_board=args.require_board,
            min_valid_fraction=args.min_valid_fraction,
        )
        print(json.dumps(manifest, indent=2), flush=True)
        return 0
    except (MaskGenerationError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
