"""Offline tests for scene masks and Graphdeco PLY compatibility assets."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from nero_vla_tools.geometry import generate_scene_masks as gm
from nero_vla_tools.geometry import ply_backend_compat as pc
from nero_vla_tools.geometry import transform_gaussian_ply as gs


class MaskTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def make_image(self, path, h=200, w=200, value=90):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        img = np.full((h, w, 3), value, dtype=np.uint8)
        ok, encoded = cv2.imencode(path.suffix, img)
        self.assertTrue(ok)
        path.write_bytes(encoded.tobytes())
        return path

    def test_anchor_mask_geometry_and_margin(self):
        corners = np.array([[20, 20], [80, 20], [80, 80], [20, 80]], dtype=np.float64)
        mask = gm.generate_anchor_mask((100, 100), corners, margin_px=5)
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(set(np.unique(mask).tolist()), {0, 255})
        self.assertEqual(mask[50, 50], 0)  # board
        self.assertEqual(mask[5, 5], 255)  # background
        self.assertEqual(mask[17, 50], 0)  # inside 5 px margin
        self.assertEqual(mask[13, 50], 255)  # outside 5 px margin
        frac = gm.validate_mask(mask, (100, 100), min_valid_fraction=0.4)
        self.assertGreater(frac, 0.4)
        self.assertLess(frac, 1.0)

    def test_anchor_process_with_injected_detector(self):
        imgs = self.dir / "images"
        self.make_image(imgs / "a.png")
        self.make_image(imgs / "b.png")
        corners = np.array([[40, 40], [160, 40], [160, 160], [40, 160]], dtype=np.float64)
        out = self.dir / "masks"
        manifest = gm.process_images(
            imgs,
            out,
            mode="anchor_board",
            detector=lambda image, cols, rows: corners.copy(),
            margin_px=5,
            require_board=True,
            min_valid_fraction=0.4,
            manifest_path=self.dir / "manifest.json",
        )
        self.assertEqual(manifest["processed_count"], 2)
        self.assertFalse(manifest["hardware_verified"])
        self.assertEqual(len(manifest["frames"]), 2)
        for f in manifest["frames"]:
            mp = out / f["mask_relative_path"]
            self.assertTrue(mp.is_file())
            m = cv2.imdecode(np.frombuffer(mp.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            self.assertEqual(m.shape, (200, 200))
            self.assertEqual(set(np.unique(m).tolist()), {0, 255})
        self.assertTrue((self.dir / "manifest.json").is_file())

    def test_anchor_missing_board_rejected(self):
        imgs = self.dir / "images"
        self.make_image(imgs / "a.png")
        with self.assertRaises(gm.MaskGenerationError) as ctx:
            gm.process_images(
                imgs,
                self.dir / "out",
                mode="anchor_board",
                detector=lambda image, cols, rows: None,
                require_board=True,
            )
        self.assertEqual(ctx.exception.code, "BOARD_NOT_FOUND")

    def test_clean_plate_no_roi_is_all_valid(self):
        mask = gm.generate_clean_plate_mask((120, 160))
        self.assertEqual(mask.dtype, np.uint8)
        self.assertTrue(np.all(mask == 255))
        self.assertEqual(gm.validate_mask(mask, (120, 160), 0.4), 1.0)

    def test_clean_plate_roi_global_and_frame(self):
        poly = np.array([[0, 0], [50, 0], [50, 200], [0, 200]], dtype=np.float64)
        mask = gm.generate_clean_plate_mask((200, 200), {"global": poly.tolist()})
        self.assertEqual(mask[100, 10], 0)
        self.assertEqual(mask[100, 100], 255)
        frame_mask = gm.generate_clean_plate_mask(
            (200, 200), {"frames": {"a.png": poly.tolist()}}, frame_name="a.png"
        )
        self.assertEqual(frame_mask[100, 10], 0)
        self.assertEqual(frame_mask[100, 100], 255)
        # Inhomogeneous multi-polygon list (triangle + pentagon) must not crash NumPy 2.x
        tri = [[0, 0], [30, 0], [0, 30]]
        pent = [[160, 160], [195, 160], [199, 180], [180, 199], [160, 190]]
        multi_mask = gm.generate_clean_plate_mask((200, 200), {"global": [tri, pent]})
        self.assertEqual(multi_mask[5, 5], 0)
        self.assertEqual(multi_mask[175, 175], 0)
        self.assertEqual(multi_mask[100, 100], 255)

    def test_unicode_image_and_mask_paths(self):
        images = self.dir / "中文图像"
        self.make_image(images / "帧一.png", h=32, w=48)
        output = self.dir / "掩码输出"
        result = gm.process_images(images, output, mode="clean_plate")
        self.assertEqual(result["processed_count"], 1)
        mask_path = output / result["frames"][0]["mask_relative_path"]
        decoded = cv2.imdecode(
            np.frombuffer(mask_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED
        )
        self.assertEqual(decoded.shape, (32, 48))
        self.assertTrue(np.all(decoded == 255))

    def test_anchor_real_opencv_chessboard_detection(self):
        # Render an actual 11x8 inner-corner (12x9 squares) chessboard and detect via real cv2 SB
        sq = 24
        h, w = 420, 520
        img = np.full((h, w, 3), 235, dtype=np.uint8)
        x0, y0 = 100, 90
        for r in range(9):
            for c in range(12):
                if (r + c) % 2 == 0:
                    img[y0 + r * sq : y0 + (r + 1) * sq, x0 + c * sq : x0 + (c + 1) * sq] = 20
        corners = gm.detect_chessboard_corners(img, cols=11, rows=8, detector=None)
        self.assertIsNotNone(corners)
        self.assertEqual(corners.shape, (88, 2))
        mask = gm.generate_anchor_mask(img.shape, corners, margin_px=28)
        self.assertEqual(mask[y0 + 4 * sq, x0 + 6 * sq], 0)
        self.assertEqual(mask[10, 10], 255)
        frac = gm.validate_mask(mask, img.shape, min_valid_fraction=0.4)
        self.assertGreater(frac, 0.4)

    def test_mask_contract_rejections(self):
        good = np.full((10, 10), 255, dtype=np.uint8)
        with self.assertRaises(gm.MaskContractError) as ctx:
            gm.validate_mask(good, (12, 12), 0.4)
        self.assertEqual(ctx.exception.code, "SHAPE_MISMATCH")
        with self.assertRaises(gm.MaskContractError) as ctx:
            gm.validate_mask(np.zeros((10, 10), dtype=np.uint8), (10, 10), 0.4)
        self.assertEqual(ctx.exception.code, "EMPTY_MASK")
        low = np.zeros((10, 10), dtype=np.uint8)
        low[:2, :] = 255
        with self.assertRaises(gm.MaskContractError) as ctx:
            gm.validate_mask(low, (10, 10), 0.4)
        self.assertEqual(ctx.exception.code, "VALID_FRACTION_TOO_LOW")
        bad = good.copy()
        bad[0, 0] = 128
        with self.assertRaises(gm.MaskContractError) as ctx:
            gm.validate_mask(bad, (10, 10), 0.4)
        self.assertEqual(ctx.exception.code, "NON_BINARY_MASK")
        with self.assertRaises(gm.MaskContractError) as ctx:
            gm.validate_mask(good.astype(np.float32), (10, 10), 0.4)
        self.assertEqual(ctx.exception.code, "BAD_MASK_DTYPE")

    def test_process_low_valid_fraction_rejected(self):
        imgs = self.dir / "images_low"
        self.make_image(imgs / "a.png")
        corners = np.array([[20, 20], [180, 20], [180, 180], [20, 180]], dtype=np.float64)
        with self.assertRaises(gm.MaskGenerationError) as ctx:
            gm.process_images(
                imgs,
                self.dir / "out_low",
                mode="anchor_board",
                detector=lambda image, cols, rows: corners.copy(),
                margin_px=0,
                require_board=True,
                min_valid_fraction=0.4,
            )
        self.assertEqual(ctx.exception.code, "VALID_FRACTION_TOO_LOW")

    def test_cli_clean_plate_smoke(self):
        imgs = self.dir / "images_cli"
        self.make_image(imgs / "a.png")
        self.make_image(imgs / "b.png")
        out = self.dir / "masks_cli"
        manifest_path = self.dir / "cli_manifest.json"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = gm.main(
                [
                    "--mode",
                    "clean_plate",
                    "--images-dir",
                    str(imgs),
                    "--output-dir",
                    str(out),
                    "--manifest",
                    str(manifest_path),
                ]
            )
        self.assertEqual(rc, 0)
        obj = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertFalse(obj["hardware_verified"])
        self.assertEqual(obj["processed_count"], 2)
        self.assertEqual(obj["valid_fraction"]["min"], 1.0)
        for f in obj["frames"]:
            self.assertTrue((out / f["mask_relative_path"]).is_file())


class PLYCompatTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _patch_field(self, path, field, value):
        path = Path(path)
        raw = path.read_bytes()
        marker = raw.find(b"end_header")
        end = marker + len(b"end_header")
        while raw[end : end + 1] in (b"\n", b"\r"):
            end += 1
        header = raw[:end].decode("ascii")
        props = [ln.split()[2] for ln in header.splitlines() if ln.startswith("property ")]
        count = int(
            next(ln.split()[2] for ln in header.splitlines() if ln.startswith("element vertex "))
        )
        dtype = np.dtype([(p, "<f4") for p in props])
        arr = np.frombuffer(raw, dtype=dtype, count=count, offset=end).copy()
        arr[field] = value
        path.write_bytes(raw[:end] + arr.tobytes())

    def _write_missing_field_ply(self, path):
        props = [
            "x",
            "y",
            "z",
            "f_dc_0",
            "f_dc_2",
            "opacity",
            "scale_0",
            "scale_1",
            "scale_2",
            "rot_0",
            "rot_1",
            "rot_2",
            "rot_3",
        ]
        header = ["ply", "format binary_little_endian 1.0", "element vertex 1"]
        header += [f"property float {p}" for p in props]
        header.append("end_header")
        dtype = np.dtype([(p, "<f4") for p in props])
        arr = np.zeros(1, dtype=dtype)
        Path(path).write_bytes(("\n".join(header) + "\n").encode("ascii") + arr.tobytes())

    def test_known_asset_contract(self):
        path = self.dir / "known.ply"
        pc.generate_asset(path)
        report = pc.verify_graphdeco_ply_contract(path)
        self.assertTrue(report["valid"])
        self.assertFalse(report["hardware_verified"])
        self.assertLess(report["max_roundtrip_error"], 1e-5)
        self.assertLess(report["max_sh_error"], 1e-5)
        self.assertEqual(report["sh_degree"], 3)
        got = gs.read_gaussian_ply(path)
        self.assertTrue(np.all((got["scale"].max(axis=1) - got["scale"].min(axis=1)) > 1e-3))

    def test_multi_asset_contract(self):
        path = self.dir / "multi.ply"
        pc.generate_asset(path, multi=True)
        report = pc.verify_graphdeco_ply_contract(path)
        self.assertEqual(report["count"], 4)
        self.assertTrue(report["valid"])

    def test_corrupt_nan_scale_rejected(self):
        path = self.dir / "nan_scale.ply"
        pc.generate_asset(path)
        self._patch_field(path, "scale_0", np.nan)
        with self.assertRaises(pc.PLYContractError):
            pc.verify_graphdeco_ply_contract(path)

    def test_corrupt_zero_quaternion_rejected(self):
        path = self.dir / "zero_quat.ply"
        pc.generate_asset(path)
        for field in ("rot_0", "rot_1", "rot_2", "rot_3"):
            self._patch_field(path, field, 0.0)
        with self.assertRaises(pc.PLYContractError):
            pc.verify_graphdeco_ply_contract(path)

    def test_missing_field_rejected(self):
        path = self.dir / "missing.ply"
        self._write_missing_field_ply(path)
        with self.assertRaises(pc.PLYContractError):
            pc.verify_graphdeco_ply_contract(path)

    def test_gsplat_unavailable_is_structured(self):
        path = self.dir / "gsplat.ply"
        pc.generate_asset(path)
        report = pc.verify_gsplat_rasterization(path)
        self.assertIn("available", report)
        self.assertFalse(report["hardware_verified"])
        if not report["available"]:
            self.assertEqual(report["status"], "UNAVAILABLE")
            self.assertIn("reason", report)
        else:
            self.assertEqual(report["status"], "READY_NOT_EXECUTED")

    def test_real_export_mode_unnormalized_quat_and_flat_splat(self):
        path = self.dir / "real_splat.ply"
        data = pc.known_asset(multi=True)
        data["rot"] = data["rot"] * 2.5  # unnormalized raw optimization quat
        data["scale"][0] = [-14.5, -3.2, -2.8]  # flat surface splat: exp(2*-14.5) < 1e-12
        gs.write_gaussian_ply(path, data)
        # Strict default must still reject
        with self.assertRaises(pc.PLYContractError):
            pc.verify_graphdeco_ply_contract(path)
        # Real-export mode accepts while keeping Sim(3) & SH checks strict
        rep = pc.verify_graphdeco_ply_contract(
            path, require_anisotropic=False, require_unit_quat=False, min_eigval=0.0
        )
        self.assertTrue(rep["valid"])
        self.assertLess(rep["max_roundtrip_error"], 1e-5)
        self.assertLess(rep["max_sh_error"], 1e-5)
        self.assertIn("quat_nonzero", rep["checks"])
        self.assertIn("covariance_psd_real", rep["checks"])
        # CLI --real-export works too
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = pc.main(["--verify-cpu", str(path), "--real-export"])
        self.assertEqual(rc, 0)
        self.assertTrue(json.loads(buf.getvalue())["cpu"]["valid"])
        # Zero quaternion must STILL be rejected in real-export mode
        for field in ("rot_0", "rot_1", "rot_2", "rot_3"):
            self._patch_field(path, field, 0.0)
        with self.assertRaises(pc.PLYContractError):
            pc.verify_graphdeco_ply_contract(
                path, require_anisotropic=False, require_unit_quat=False, min_eigval=0.0
            )

    def test_cli_smoke(self):
        path = self.dir / "cli.ply"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = pc.main(
                [
                    "--generate-asset",
                    str(path),
                    "--verify-cpu",
                    str(path),
                    "--verify-gsplat",
                    str(path),
                ]
            )
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertFalse(out["hardware_verified"])
        self.assertTrue(out["cpu"]["valid"])
        self.assertIn("gsplat", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
