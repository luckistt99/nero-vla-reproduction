"""Offline CPU tests for the Splatfacto wrapper and NAS archive."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from nero_vla_tools.geometry import run_splatfacto_and_archive as rsa
from nero_vla_tools.geometry import transform_gaussian_ply as gs
from nero_vla_tools.geometry import align_sfm_to_robot_base as align


def write_sparse_ply(path, n):
    lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {n}",
        "property float x",
        "property float y",
        "property float z",
        "end_header",
    ]
    rows = [f"{i * 0.001:.6f} 0 0" for i in range(n)]
    Path(path).write_text("\n".join(lines + rows) + "\n", encoding="ascii")


def make_ns(
    root,
    *,
    n=60,
    convention="nerfstudio_opengl_c2w",
    masks=False,
    mask_mode="ok",
    eval_idx=(0, 2),
    write_ply=True,
):
    ns = Path(root) / "ns"
    ns.mkdir(parents=True, exist_ok=True)
    frames = []
    for i in range(3):
        fr = {"file_path": f"images/{i}.png"}
        if masks:
            fr["mask_path"] = f"masks/{i}.png"
            if mask_mode == "ok":
                (ns / "masks").mkdir(exist_ok=True)
                (ns / "masks" / f"{i}.png").write_bytes(b"mask")
            elif mask_mode == "empty":
                (ns / "masks").mkdir(exist_ok=True)
                (ns / "masks" / f"{i}.png").write_bytes(b"")
        frames.append(fr)
    transforms = {
        "camera_convention": convention,
        "ply_file_path": "sparse_pc.ply",
        "frames": frames,
        "eval_frame_indices": list(eval_idx),
    }
    (ns / "transforms.json").write_text(json.dumps(transforms), encoding="utf-8")
    if write_ply:
        write_sparse_ply(ns / "sparse_pc.ply", n)
    return ns


def random_proper_rotation(rng):
    U, _, Vt = np.linalg.svd(rng.normal(size=(3, 3)))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def graphdeco_data(n=4, seed=1):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return {
        "count": n,
        "xyz": rng.normal(size=(n, 3)).astype(np.float32),
        "normals": rng.normal(size=(n, 3)).astype(np.float32),
        "f_dc": rng.normal(size=(n, 3)).astype(np.float32),
        "f_rest": rng.normal(size=(n, 3, 15)).astype(np.float32),
        "opacity": rng.normal(size=(n, 1)).astype(np.float32),
        "scale": (rng.normal(size=(n, 3)) * 0.4).astype(np.float32),
        "rot": q.astype(np.float32),
        "sh_degree": 3,
        "conventions": dict(gs.CONVENTIONS),
    }


class SplatfactoWrapperTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_validate_normal_and_masks(self):
        ns = make_ns(self.dir, masks=True)
        out = rsa.validate_nerfstudio_inputs(ns)
        self.assertEqual(out["sparse_points"], 60)
        self.assertEqual(out["num_frames"], 3)
        self.assertEqual(out["eval_frame_indices"], [0, 2])
        masked = rsa.validate_nerfstudio_inputs(ns, require_masks=True)
        self.assertEqual(len(masked["masks"]), 3)

    def test_validate_missing_sparse_few_points_bad_convention(self):
        ns = make_ns(self.dir, write_ply=False)
        with self.assertRaises(rsa.NerfstudioInputError) as ctx:
            rsa.validate_nerfstudio_inputs(ns)
        self.assertEqual(ctx.exception.code, "SPARSE_PLY_MISSING")

        ns2 = make_ns(self.dir / "few", n=10)
        with self.assertRaises(rsa.NerfstudioInputError) as ctx:
            rsa.validate_nerfstudio_inputs(ns2)
        self.assertEqual(ctx.exception.code, "SPARSE_POINTS_TOO_FEW")

        ns3 = make_ns(self.dir / "conv", convention="opencv")
        with self.assertRaises(rsa.NerfstudioInputError) as ctx:
            rsa.validate_nerfstudio_inputs(ns3)
        self.assertEqual(ctx.exception.code, "CAMERA_CONVENTION_MISMATCH")

    def test_validate_missing_or_empty_mask(self):
        ns = make_ns(self.dir / "mask_missing", masks=True, mask_mode="missing")
        with self.assertRaises(rsa.NerfstudioInputError) as ctx:
            rsa.validate_nerfstudio_inputs(ns, require_masks=True)
        self.assertEqual(ctx.exception.code, "MASK_MISSING")
        ns2 = make_ns(self.dir / "mask_empty", masks=True, mask_mode="empty")
        with self.assertRaises(rsa.NerfstudioInputError) as ctx:
            rsa.validate_nerfstudio_inputs(ns2, require_masks=True)
        self.assertEqual(ctx.exception.code, "MASK_MISSING")

    def test_validate_eval_indices_invalid(self):
        ns = make_ns(self.dir / "eval", eval_idx=(0, 9))
        with self.assertRaises(rsa.NerfstudioInputError) as ctx:
            rsa.validate_nerfstudio_inputs(ns)
        self.assertEqual(ctx.exception.code, "EVAL_FRAME_INDEX_INVALID")

    def test_build_train_and_export_cmd(self):
        cmd = rsa.build_splatfacto_train_cmd("ns", "out", ns_train_bin="ns-train")
        for token in (
            "--load-3D-points",
            "True",
            "--orientation-method",
            "none",
            "--center-method",
            "none",
            "--auto-scale-poses",
            "False",
        ):
            self.assertIn(token, cmd)
        self.assertEqual(cmd[1], "splatfacto")
        exp = rsa.build_splatfacto_export_cmd("cfg.yml", "export", ns_export_bin="ns-export")
        self.assertEqual(exp[0], "ns-export")
        self.assertEqual(exp[1], "gaussian-splat")
        self.assertIn("--load-config", exp)
        self.assertIn("--output-dir", exp)

    def test_cli_dry_run_writes_preflight_without_subprocess(self):
        ns = make_ns(self.dir)
        out = self.dir / "out"
        preflight = self.dir / "preflight.json"
        buf = io.StringIO()
        with mock.patch.object(rsa.subprocess, "run", side_effect=AssertionError("must not run")):
            with contextlib.redirect_stdout(buf):
                rc = rsa.main(
                    [
                        "--ns-dir",
                        str(ns),
                        "--output-dir",
                        str(out),
                        "--dry-run",
                        "--preflight-json",
                        str(preflight),
                    ]
                )
        self.assertEqual(rc, 0)
        self.assertTrue(preflight.is_file())
        obj = json.loads(preflight.read_text(encoding="utf-8"))
        self.assertTrue(obj["dry_run"])
        self.assertFalse(obj["hardware_verified"])
        self.assertIn("--load-3D-points", obj["train_cmd"])
        self.assertIn("--orientation-method", obj["train_cmd"])

    def test_post_export_validate_and_align(self):
        raw = self.dir / "raw.ply"
        data = graphdeco_data()
        gs.write_gaussian_ply(raw, data)
        aligned = self.dir / "aligned.ply"
        rng = np.random.default_rng(3)
        R = random_proper_rotation(rng)
        t = np.array([0.2, -0.1, 0.4])
        s = 1.3
        aj = self.dir / "alignment.json"
        aj.write_text(json.dumps({"R": R.tolist(), "t": t.tolist(), "s": s}), encoding="utf-8")
        receipt = rsa.post_export_validate_and_align(
            raw, alignment_json=aj, aligned_ply_path=aligned
        )
        self.assertTrue(receipt["valid"])
        self.assertFalse(receipt["hardware_verified"])
        got = gs.read_gaussian_ply(aligned)
        expect_mu = s * (np.asarray(data["xyz"], dtype=np.float64) @ R.T) + t
        np.testing.assert_allclose(got["xyz"], expect_mu, atol=1e-5)
        dirs = rng.normal(size=(40, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        a = gs.eval_sh_graphdeco(data["f_dc"], data["f_rest"], dirs, 3)
        b = gs.eval_sh_graphdeco(got["f_dc"], got["f_rest"], dirs @ R.T, 3)
        self.assertLess(float(np.max(np.abs(a - b))), 1e-5)

    def test_post_export_with_dataparser_and_sfm_to_base(self):
        raw = self.dir / "raw2.ply"
        data = graphdeco_data(seed=2)
        gs.write_gaussian_ply(raw, data)
        rng = np.random.default_rng(4)
        R_ns = random_proper_rotation(rng)
        t_ns = np.array([0.05, -0.03, 0.2])
        ns_scale = 0.7
        T = np.hstack([R_ns, t_ns.reshape(3, 1)])
        R_sb = random_proper_rotation(rng)
        t_sb = np.array([0.3, 0.1, -0.2])
        s_sb = 1.1
        dp = self.dir / "dataparser_transforms.json"
        dp.write_text(json.dumps({"transform": T.tolist(), "scale": ns_scale}), encoding="utf-8")
        aj = self.dir / "alignment2.json"
        aj.write_text(
            json.dumps(
                {
                    "dataparser_transforms": str(dp),
                    "sfm_to_base": {"R": R_sb.tolist(), "t": t_sb.tolist(), "s": s_sb},
                }
            ),
            encoding="utf-8",
        )
        aligned = self.dir / "aligned2.ply"
        receipt = rsa.post_export_validate_and_align(
            raw, alignment_json=aj, aligned_ply_path=aligned
        )
        self.assertEqual(receipt["alignment_mode"]["mode"], "dataparser_then_sfm_to_base")
        R2, t2, s2 = align.compose_sfm_nerfstudio_to_base(T, ns_scale, R_sb, t_sb, s_sb)
        got = gs.read_gaussian_ply(aligned)
        expect = s2 * (np.asarray(data["xyz"], dtype=np.float64) @ R2.T) + t2
        np.testing.assert_allclose(got["xyz"], expect, atol=1e-5)

    def test_archive_directory_and_file(self):
        artifacts = self.dir / "artifacts"
        (artifacts / "sub").mkdir(parents=True)
        (artifacts / "a.txt").write_bytes(b"alpha" * 100)
        (artifacts / "sub" / "b.bin").write_bytes(bytes(range(256)))
        standalone = self.dir / "c.txt"
        standalone.write_bytes(b"standalone")
        nas = self.dir / "nas"
        manifest = rsa.archive_artifacts_to_nas([artifacts, standalone], nas)
        self.assertEqual(manifest["file_count"], 3)
        self.assertEqual(
            manifest["total_bytes"],
            sum(
                p.stat().st_size
                for p in (artifacts / "a.txt", artifacts / "sub" / "b.bin", standalone)
            ),
        )
        manifest_file = nas / "archive_manifest.json"
        self.assertTrue(manifest_file.is_file())
        got = json.loads(manifest_file.read_text(encoding="utf-8"))
        self.assertEqual(got["file_count"], 3)
        rels = {Path(f["relative_path"]).as_posix() for f in got["files"]}
        self.assertEqual(rels, {"artifacts/a.txt", "artifacts/sub/b.bin", "c.txt"})
        for f in got["files"]:
            target = nas / f["relative_path"]
            self.assertTrue(target.is_file())
            self.assertFalse(target.is_symlink())
            self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(), f["sha256"])

    def test_archive_tamper_detected(self):
        src = self.dir / "artifact.txt"
        src.write_bytes(b"real-content")
        nas = self.dir / "nas_tamper"

        def corrupt_copy(s, d, *a, **k):
            Path(d).parent.mkdir(parents=True, exist_ok=True)
            Path(d).write_bytes(b"tampered")

        with mock.patch.object(rsa.shutil, "copy2", side_effect=corrupt_copy):
            with self.assertRaises(rsa.ArchiveError):
                rsa.archive_artifacts_to_nas([src], nas)
        self.assertFalse((nas / "archive_manifest.json").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
