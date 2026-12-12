"""Synthetic regression tests for the offline 3DGS / Sim(3) / SfM tools."""

from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from nero_vla_tools.geometry import align_sfm_to_robot_base as align
from nero_vla_tools.geometry import transform_gaussian_ply as gs


def random_proper_rotation(rng):
    A = rng.normal(size=(3, 3))
    U, _, Vt = np.linalg.svd(A)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-8:
        x = np.cross(np.array([0.0, 1.0, 0.0]), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    P = np.eye(4)
    P[:3, :3] = np.stack([x, y, z], axis=1)
    P[:3, 3] = eye
    return P


def gaussian_data(n=4, degree=3, normals=True, seed=3):
    rng = np.random.default_rng(seed)
    k = gs.SH_COUNTS[degree]
    q = rng.normal(size=(n, 4))
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    return {
        "count": n,
        "xyz": rng.normal(size=(n, 3)).astype(np.float32),
        "normals": rng.normal(size=(n, 3)).astype(np.float32) if normals else None,
        "f_dc": rng.normal(size=(n, 3)).astype(np.float32),
        "f_rest": rng.normal(size=(n, 3, k)).astype(np.float32),
        "opacity": rng.normal(size=(n, 1)).astype(np.float32),
        "scale": (rng.normal(size=(n, 3)) * 0.4).astype(np.float32),
        "rot": q.astype(np.float32),
        "sh_degree": degree,
        "conventions": dict(gs.CONVENTIONS),
    }


def board_and_views(noise_px=0.0, seed=7, n_views=7):
    rng = np.random.default_rng(seed)
    xs = np.linspace(-0.12, 0.12, 6)
    ys = np.linspace(-0.08, 0.08, 5)
    board = np.array([[x, y, 0.0] for x in xs for y in ys], dtype=np.float64)
    center = board.mean(axis=0)
    K = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]])
    poses = []
    for i in range(n_views):
        az = 2.0 * math.pi * i / n_views
        eye = center + np.array([0.65 * math.cos(az), 0.65 * math.sin(az), 0.35])
        poses.append(look_at(eye, center))
    obs = []
    for P in poses:
        uv, _ = align.project_world_points(board, P, K)
        if noise_px:
            uv = uv + rng.normal(scale=noise_px, size=uv.shape)
        obs.append(uv)
    return board, poses, K, obs


class GaussianPLYTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _roundtrip(self, data):
        path = self.dir / f"g_{data['sh_degree']}_{data['normals'] is not None}.ply"
        receipt = gs.write_gaussian_ply(path, data)
        got = gs.read_gaussian_ply(path)
        self.assertEqual(receipt["count"], data["xyz"].shape[0])
        self.assertEqual(got["sh_degree"], data["sh_degree"])
        self.assertEqual(got["conventions"], gs.CONVENTIONS)
        for key in ("xyz", "f_dc", "f_rest", "opacity", "scale", "rot"):
            np.testing.assert_array_equal(got[key], np.asarray(data[key], dtype=np.float32))
        if data["normals"] is None:
            self.assertIsNone(got["normals"])
        else:
            np.testing.assert_array_equal(
                got["normals"], np.asarray(data["normals"], dtype=np.float32)
            )
        return path, got

    def test_ply_deg0_with_normals_bit_exact(self):
        data = gaussian_data(degree=0, normals=True, seed=1)
        self._roundtrip(data)

    def test_ply_deg3_without_normals_bit_exact(self):
        data = gaussian_data(degree=3, normals=False, seed=2)
        self._roundtrip(data)

    def test_ply_deg3_with_normals_bit_exact(self):
        data = gaussian_data(degree=3, normals=True, seed=4)
        self._roundtrip(data)

    def test_ply_rejects_zero_quaternion_and_nonfinite(self):
        data = gaussian_data(degree=3, seed=5)
        data["rot"][0] = 0.0
        with self.assertRaises(ValueError):
            gs.write_gaussian_ply(self.dir / "bad.ply", data)
        data = gaussian_data(degree=3, seed=6)
        data["xyz"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            gs.write_gaussian_ply(self.dir / "bad2.ply", data)

    def test_cli_receipt(self):
        data = gaussian_data(degree=3, seed=8)
        inp = self.dir / "in.ply"
        gs.write_gaussian_ply(inp, data)
        tf = self.dir / "tf.json"
        R = random_proper_rotation(np.random.default_rng(9))
        tf.write_text(
            json.dumps({"R": R.tolist(), "t": [0.1, -0.2, 0.3], "s": 1.4}), encoding="utf-8"
        )
        out = self.dir / "out.ply"
        receipt = self.dir / "receipt.json"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = gs.main(
                [
                    "--input-ply",
                    str(inp),
                    "--output-ply",
                    str(out),
                    "--transform-json",
                    str(tf),
                    "--receipt-json",
                    str(receipt),
                ]
            )
        self.assertEqual(rc, 0)
        obj = json.loads(receipt.read_text(encoding="utf-8"))
        self.assertFalse(obj["hardware_verified"])
        self.assertEqual(obj["conventions"], gs.CONVENTIONS)
        self.assertEqual(
            obj["input_sha256"], __import__("hashlib").sha256(inp.read_bytes()).hexdigest()
        )
        self.assertEqual(obj["sha256"], __import__("hashlib").sha256(out.read_bytes()).hexdigest())
        got = gs.read_gaussian_ply(out)
        self.assertEqual(got["count"], data["xyz"].shape[0])


class Sim3AndSHTests(unittest.TestCase):
    def test_center_covariance_normals_and_quaternion(self):
        rng = np.random.default_rng(10)
        R = random_proper_rotation(rng)
        s = 1.7
        t = np.array([0.3, -0.4, 0.5])
        for degree in (1, 2, 3):
            data = gaussian_data(n=3, degree=degree, normals=True, seed=11 + degree)
            out = gs.transform_gaussians_sim3(data, R, t, s)
            np.testing.assert_allclose(
                out["xyz"], s * (np.asarray(data["xyz"]) @ R.T) + t, atol=1e-12
            )
            np.testing.assert_allclose(out["normals"], np.asarray(data["normals"]) @ R.T, atol=1e-6)
            for i in range(len(data["xyz"])):
                q = np.asarray(data["rot"][i], dtype=np.float64)
                q2 = np.asarray(out["rot"][i], dtype=np.float64)
                self.assertAlmostEqual(float(np.linalg.norm(q2)), 1.0, places=12)
                Rq = gs.rotmat_from_quat(q)
                Rq2 = gs.rotmat_from_quat(q2)
                sig = (
                    Rq @ np.diag(np.exp(np.asarray(data["scale"][i], dtype=np.float64)) ** 2) @ Rq.T
                )
                sig2 = (
                    Rq2
                    @ np.diag(np.exp(np.asarray(out["scale"][i], dtype=np.float64)) ** 2)
                    @ Rq2.T
                )
                np.testing.assert_allclose(sig2, s * s * (R @ sig @ R.T), atol=1e-5)

    def test_compose_invert_sim3_roundtrip(self):
        rng = np.random.default_rng(101)
        R1 = random_proper_rotation(rng)
        R2 = random_proper_rotation(rng)
        t1 = rng.normal(size=3)
        t2 = rng.normal(size=3)
        s1, s2 = 0.7, 1.9
        p = rng.normal(size=(20, 3))
        R, t, s = gs.compose_sim3(R2, t2, s2, R1, t1, s1)
        direct = s2 * (R2 @ (s1 * (p @ R1.T) + t1).T).T + t2
        np.testing.assert_allclose(s * (p @ R.T) + t, direct, atol=1e-12)
        Ri, ti, si = gs.invert_sim3(R, t, s)
        np.testing.assert_allclose(si * ((s * (p @ R.T) + t) @ Ri.T) + ti, p, atol=1e-10)

    def test_sh_invariance_deg1_2_3(self):
        rng = np.random.default_rng(12)
        R = random_proper_rotation(rng)
        dirs = rng.normal(size=(200, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        for deg in (1, 2, 3):
            data = gaussian_data(n=2, degree=deg, normals=True, seed=20 + deg)
            out = gs.transform_gaussians_sim3(data, R, np.array([0.1, 0.2, -0.3]), 1.3)
            a = gs.eval_sh_graphdeco(data["f_dc"], data["f_rest"], dirs, deg)
            b = gs.eval_sh_graphdeco(out["f_dc"], out["f_rest"], dirs @ R.T, deg)
            self.assertLess(float(np.max(np.abs(a - b))), 1e-5)

    def test_sh_rotation_flat_and_3d_shapes(self):
        rng = np.random.default_rng(13)
        R = random_proper_rotation(rng)
        f3 = rng.normal(size=(2, 3, 8))
        out3 = gs.rotate_sh_coefficients(f3, R, 2)
        self.assertEqual(out3.shape, (2, 3, 8))
        out2 = gs.rotate_sh_coefficients(f3.reshape(2, 24), R, 2)
        self.assertEqual(out2.shape, (2, 24))
        np.testing.assert_allclose(out2, out3.reshape(2, 24))

    def test_eval_sh_single_gaussian_shapes(self):
        data = gaussian_data(n=1, degree=2, seed=41)
        fdc = data["f_dc"][0]
        fr = data["f_rest"][0]
        dirs = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        single = gs.eval_sh_graphdeco(fdc, fr, dirs, 2)
        self.assertEqual(single.shape, (2, 3))
        batch = gs.eval_sh_graphdeco(data["f_dc"], data["f_rest"], dirs, 2)
        self.assertEqual(batch.shape, (1, 2, 3))
        np.testing.assert_allclose(single, batch[0])

    def test_camera_pose_and_depth_scaling(self):
        rng = np.random.default_rng(14)
        Rcam = random_proper_rotation(rng)
        cam = np.eye(4)
        cam[:3, :3] = Rcam
        cam[:3, 3] = np.array([0.2, -0.1, 0.4])
        K = np.array([[700.0, 0.0, 320.0], [0.0, 700.0, 240.0], [0.0, 0.0, 1.0]])
        p_cam = np.array([0.1, 0.2, 1.5])
        p_world = Rcam @ p_cam + cam[:3, 3]
        uv, z = align.project_world_points(p_world.reshape(1, 3), cam, K)
        Rsim = random_proper_rotation(np.random.default_rng(15))
        tsim = np.array([-0.5, 0.3, 0.2])
        ssim = 1.8
        cam2 = gs.transform_camera_poses_sim3([cam], Rsim, tsim, ssim)[0]
        p2 = ssim * p_cam
        w2 = cam2[:3, :3] @ p2 + cam2[:3, 3]
        uv2, z2 = align.project_world_points(w2.reshape(1, 3), cam2, K)
        np.testing.assert_allclose(uv2, uv, atol=1e-6)
        self.assertAlmostEqual(float(z2[0]), ssim * float(z[0]), places=9)


class SfMAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.board, self.poses, self.K, self.obs = board_and_views()
        self.rng = np.random.default_rng(21)

    def tearDown(self):
        self.tmp.cleanup()

    def test_planar_triangulation_noiseless_and_sim3_fit(self):
        pts, diag = align.triangulate_multiview_points(
            self.obs, self.poses, [self.K] * len(self.obs)
        )
        np.testing.assert_allclose(pts, self.board, atol=1e-6)
        self.assertLess(diag["reprojection_error_px"]["max"], 1e-6)
        self.assertGreaterEqual(diag["parallax_deg"]["max"], 5.0)
        R = random_proper_rotation(np.random.default_rng(22))
        t = np.array([0.4, -0.2, 0.7])
        s = 1.25
        dst = s * (self.board @ R.T) + t
        Rf, tf, sf = align.fit_proper_sim3_umeyama(pts, dst)
        np.testing.assert_allclose(Rf, R, atol=1e-6)
        np.testing.assert_allclose(tf, t, atol=1e-6)
        self.assertAlmostEqual(sf, s, places=6)

    def test_planar_triangulation_with_pixel_noise(self):
        _, _, _, obs = board_and_views(noise_px=0.3, seed=31)
        pts, diag = align.triangulate_multiview_points(obs, self.poses, [self.K] * len(obs))
        self.assertGreater(diag["reprojection_error_px"]["median"], 0.0)
        R = random_proper_rotation(np.random.default_rng(23))
        t = np.array([-0.3, 0.5, 0.1])
        s = 1.1
        dst = s * (self.board @ R.T) + t
        Rf, tf, sf = align.fit_proper_sim3_umeyama(pts, dst)
        err = np.max(np.linalg.norm(sf * (pts @ Rf.T) + tf - dst, axis=1))
        self.assertLess(err, 2e-3)
        self.assertLess(
            float(np.degrees(np.arccos(np.clip((np.trace(Rf.T @ R) - 1) / 2, -1, 1)))), 0.2
        )
        self.assertLess(abs(sf - s), 0.01)

    def test_triangulation_with_distortion(self):
        dist = np.array([0.008, -0.001, 0.0004, -0.0003, 0.0])
        obs = [align.project_world_points(self.board, P, self.K, dist)[0] for P in self.poses]
        pts, diag = align.triangulate_multiview_points(
            obs, self.poses, [self.K] * len(obs), dist_list=[dist] * len(obs)
        )
        self.assertTrue(diag["distortion_used"])
        np.testing.assert_allclose(pts, self.board, atol=1e-6)

    def test_collinear_rejected(self):
        src = np.stack([np.linspace(-1, 1, 8), np.zeros(8), np.zeros(8)], axis=1)
        R = random_proper_rotation(np.random.default_rng(24))
        dst = 1.2 * (src @ R.T) + np.array([0.1, 0.2, 0.3])
        with self.assertRaises(align.Sim3FitError) as ctx:
            align.fit_proper_sim3_umeyama(src, dst)
        self.assertEqual(ctx.exception.code, "COLLINEAR_DEGENERATE")

    def test_reflection_rejected(self):
        src = np.random.default_rng(25).normal(size=(12, 3))
        R = random_proper_rotation(np.random.default_rng(26))
        mirror = np.diag([1.0, 1.0, -1.0])
        dst = 1.3 * (src @ (mirror @ R).T) + np.array([0.2, -0.1, 0.4])
        with self.assertRaises(align.Sim3FitError) as ctx:
            align.fit_proper_sim3_umeyama(src, dst)
        self.assertEqual(ctx.exception.code, "REFLECTION_DETECTED")

    def test_low_parallax_rejected(self):
        point = np.zeros((1, 3))
        K = np.array([[800.0, 0, 320.0], [0, 800.0, 240.0], [0, 0, 1.0]])
        poses = [
            look_at([0.5, 0.0, 0.0], [0.0, 0.0, 0.0]),
            look_at([0.5001, 0.0, 0.0], [0.0, 0.0, 0.0]),
            look_at([0.5, 0.0001, 0.0], [0.0, 0.0, 0.0]),
        ]
        obs = [align.project_world_points(point, P, K)[0] for P in poses]
        with self.assertRaises(align.TriangulationError) as ctx:
            align.triangulate_multiview_points(obs, poses, [K] * 3, min_parallax_deg=5.0)
        self.assertEqual(ctx.exception.code, "LOW_PARALLAX")

    def test_pnp_cross_check_pass_and_unit_mismatch(self):
        R = random_proper_rotation(np.random.default_rng(27))
        t = np.array([0.1, 0.2, 0.3])
        s = 1.15
        T_base_cam = gs.transform_camera_poses_sim3(self.poses, R, t, s)
        T_base_board = np.eye(4)
        pnp_T_cam_board = [np.linalg.inv(T) for T in T_base_cam]
        good = align.cross_check_with_pnp_trajectory(
            self.poses, pnp_T_cam_board, T_base_board, R, t, s
        )
        self.assertTrue(good["passed"])
        mm = []
        for T in T_base_cam:
            T2 = np.array(T, copy=True)
            T2[:3, 3] *= 1000.0
            mm.append(np.linalg.inv(T2))
        bad = align.cross_check_with_pnp_trajectory(self.poses, mm, T_base_board, R, t, s)
        self.assertFalse(bad["passed"])

    def test_off_plane_unverified_and_verified(self):
        R = random_proper_rotation(np.random.default_rng(28))
        t = np.array([0.1, -0.2, 0.3])
        s = 1.2
        unverified = align.evaluate_off_plane_checkpoints(None, None, R, t, s)
        self.assertFalse(unverified["off_plane_verified"])
        self.assertEqual(unverified["status"], "PLANAR_ONLY_UNVERIFIED_NORMAL")
        src = np.array([[0.1, 0.2, 0.3], [-0.2, 0.1, -0.4]])
        dst = s * (src @ R.T) + t
        verified = align.evaluate_off_plane_checkpoints(src, dst, R, t, s)
        self.assertTrue(verified["off_plane_verified"])
        self.assertEqual(verified["status"], "VERIFIED")

    def test_compose_nerfstudio_roundtrip(self):
        rng = np.random.default_rng(29)
        R_ns = random_proper_rotation(rng)
        t_ns = np.array([0.2, -0.1, 0.4])
        T = np.hstack([R_ns, t_ns.reshape(3, 1)])
        ns_scale = 0.75
        R_sb = random_proper_rotation(rng)
        t_sb = np.array([-0.4, 0.2, 0.1])
        s_sb = 1.35
        p = rng.normal(size=(10, 3))
        p_ns = ns_scale * (p @ R_ns.T + t_ns)
        p_base = s_sb * (p @ R_sb.T) + t_sb
        R2, t2, s2 = align.compose_sfm_nerfstudio_to_base(T, ns_scale, R_sb, t_sb, s_sb)
        p2 = s2 * (p_ns @ R2.T) + t2
        np.testing.assert_allclose(p2, p_base, atol=1e-9)

    def test_report_fields(self):
        R = random_proper_rotation(np.random.default_rng(30))
        t = np.array([0.1, 0.2, 0.3])
        s = 1.2
        off = align.evaluate_off_plane_checkpoints(None, None, R, t, s)
        pnp = align.cross_check_with_pnp_trajectory(
            self.poses,
            [np.linalg.inv(T) for T in gs.transform_camera_poses_sim3(self.poses, R, t, s)],
            np.eye(4),
            R,
            t,
            s,
        )
        report = align.build_alignment_report(
            sim3=(R, t, s), pnp_cross_check=pnp, off_plane=off, min_parallax_deg=5.0
        )
        self.assertIs(report["hardware_verified"], False)
        self.assertIs(report["off_plane_verified"], False)
        self.assertEqual(report["min_parallax_deg"], 5.0)
        self.assertIn("passed", report["pnp_cross_check"])
        json.dumps(report)  # must be JSON-ready


if __name__ == "__main__":
    unittest.main(verbosity=2)
