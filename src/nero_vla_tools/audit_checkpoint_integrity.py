"""Offline checkpoint-integrity audit and simulation-eval gate.

Pure Python + numpy + struct; no safetensors package, servers, GPUs or robots.
The eval gate is a diagnostic heuristic, not a real-robot success verdict.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np

MAX_HEADER_BYTES = 100 * 1024 * 1024
FROZEN_PREFIXES = ("model.paligemma_with_expert.paligemma.",)


class CheckpointIntegrityError(ValueError):
    def __init__(self, code, message):
        super().__init__(f"{code}: {message}")
        self.code = code


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise CheckpointIntegrityError("BAD_NUMBER", f"{name} must be numeric")
    v = float(value)
    if not math.isfinite(v):
        raise CheckpointIntegrityError("NONFINITE", f"{name} is NaN/Inf")
    return v


def read_safetensors_header(path):
    p = Path(path)
    if not p.is_file() or p.stat().st_size < 8:
        raise CheckpointIntegrityError("SAFETENSORS_MISSING", f"missing/truncated file: {p}")
    file_size = p.stat().st_size
    with open(p, "rb") as f:
        raw8 = f.read(8)
        if len(raw8) != 8:
            raise CheckpointIntegrityError("SAFETENSORS_TRUNCATED", f"{p}: 8-byte prefix truncated")
        hlen = struct.unpack("<Q", raw8)[0]
        if hlen == 0 or hlen > MAX_HEADER_BYTES:
            raise CheckpointIntegrityError(
                "SAFETENSORS_BAD_HEADER_LEN", f"{p}: header length {hlen}"
            )
        if 8 + hlen > file_size:
            raise CheckpointIntegrityError("SAFETENSORS_TRUNCATED", f"{p}: header extends past EOF")
        hbytes = f.read(hlen)
        if len(hbytes) != hlen:
            raise CheckpointIntegrityError("SAFETENSORS_TRUNCATED", f"{p}: short header read")
    try:
        header = json.loads(hbytes.decode("utf-8"))
    except Exception as exc:
        raise CheckpointIntegrityError("SAFETENSORS_BAD_JSON", f"{p}: {exc}") from exc
    if not isinstance(header, dict):
        raise CheckpointIntegrityError("SAFETENSORS_BAD_JSON", f"{p}: header is not an object")
    data_len = file_size - 8 - hlen
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(name, str) or not isinstance(info, dict):
            raise CheckpointIntegrityError(
                "SAFETENSORS_BAD_TENSOR", f"{p}: bad tensor entry {name!r}"
            )
        dtype = info.get("dtype")
        shape = info.get("shape")
        offsets = info.get("data_offsets")
        if not isinstance(dtype, str) or not dtype:
            raise CheckpointIntegrityError("SAFETENSORS_BAD_TENSOR", f"{p}: {name} dtype")
        if not isinstance(shape, list) or any(
            isinstance(d, bool) or not isinstance(d, (int, np.integer)) or int(d) < 0 for d in shape
        ):
            raise CheckpointIntegrityError("SAFETENSORS_BAD_TENSOR", f"{p}: {name} shape")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) for x in offsets)
        ):
            raise CheckpointIntegrityError("SAFETENSORS_BAD_TENSOR", f"{p}: {name} offsets")
        start, end = int(offsets[0]), int(offsets[1])
        if start < 0 or end < start or end > data_len:
            raise CheckpointIntegrityError(
                "SAFETENSORS_BAD_TENSOR", f"{p}: {name} offsets {start}:{end} vs data {data_len}"
            )
        tensors[name] = {
            "dtype": dtype,
            "shape": [int(x) for x in shape],
            "data_offsets": [start, end],
        }
    return tensors


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _find_key(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for value in obj.values():
            found = _find_key(value, key)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = _find_key(value, key)
            if found is not None:
                return found
    return None


def check_checkpoint_sidecars(ckpt_dir):
    root = Path(ckpt_dir)
    required = [
        "model.safetensors",
        "config.json",
        "policy_preprocessor.json",
        "policy_postprocessor.json",
        "TASK_PROMPT.txt",
        "task_identity.json",
    ]
    missing, empty, invalid = [], [], []
    if not root.is_dir():
        return {
            "ckpt_dir": str(root),
            "ok": False,
            "missing": required + ["tokenizer/"],
            "empty": [],
            "invalid": ["checkpoint directory missing"],
            "state_files": {},
            "required": required,
        }
    for name in required:
        p = root / name
        if not p.exists():
            missing.append(name)
        elif p.is_file() and p.stat().st_size == 0:
            empty.append(name)
    tok = root / "tokenizer"
    if not tok.is_dir():
        missing.append("tokenizer/")
    elif not any(tok.iterdir()):
        empty.append("tokenizer/")
    state_files = {}
    for side in ("policy_preprocessor.json", "policy_postprocessor.json"):
        p = root / side
        if not p.is_file() or p.stat().st_size == 0:
            continue
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            invalid.append(f"{side}: {exc}")
            continue
        state_file = _find_key(obj, "state_file")
        if not isinstance(state_file, str) or not state_file.strip():
            missing.append(f"{side}:state_file")
            continue
        sp = Path(state_file)
        if not sp.is_absolute():
            sp = root / sp
        state_files[side] = str(sp)
        if not sp.is_file():
            missing.append(f"{side}:state_file={state_file}")
        elif sp.stat().st_size == 0:
            empty.append(f"{side}:state_file={state_file}")
    ok = not missing and not empty and not invalid
    return {
        "ckpt_dir": str(root),
        "ok": bool(ok),
        "missing": missing,
        "empty": empty,
        "invalid": invalid,
        "state_files": state_files,
        "required": required,
    }


def _dtype_downcast(base_dtype, cand_dtype):
    order = {"F64": 6, "F32": 5, "BF16": 4, "F16": 3}
    if base_dtype in order and cand_dtype in order:
        return order[cand_dtype] < order[base_dtype]
    return False


def compare_safetensors_headers(base_path, cand_path, *, frozen_prefixes=FROZEN_PREFIXES):
    base = read_safetensors_header(base_path)
    cand = read_safetensors_header(cand_path)
    base_keys, cand_keys = set(base), set(cand)
    missing_keys = sorted(base_keys - cand_keys)
    new_keys = sorted(cand_keys - base_keys)
    shape_mismatches = {}
    dtype_mismatches = {}
    downcast_keys = []
    for name in sorted(base_keys & cand_keys):
        if base[name]["shape"] != cand[name]["shape"]:
            shape_mismatches[name] = {"base": base[name]["shape"], "cand": cand[name]["shape"]}
        if base[name]["dtype"] != cand[name]["dtype"]:
            dtype_mismatches[name] = {"base": base[name]["dtype"], "cand": cand[name]["dtype"]}
            if _dtype_downcast(base[name]["dtype"], cand[name]["dtype"]):
                downcast_keys.append(name)
    bs, cs = Path(base_path).stat().st_size, Path(cand_path).stat().st_size
    ok = not missing_keys and not new_keys and not shape_mismatches and not downcast_keys
    return {
        "base_path": str(base_path),
        "cand_path": str(cand_path),
        "base_bytes": int(bs),
        "cand_bytes": int(cs),
        "file_byte_diff": int(cs - bs),
        "base_sha256": _sha256(base_path),
        "cand_sha256": _sha256(cand_path),
        "base_tensor_count": len(base),
        "cand_tensor_count": len(cand),
        "missing_keys": missing_keys,
        "new_keys": new_keys,
        "shape_mismatches": shape_mismatches,
        "dtype_mismatches": dtype_mismatches,
        "downcast_keys": downcast_keys,
        "downcast_count": len(downcast_keys),
        "frozen_prefixes": list(frozen_prefixes),
        "ok": bool(ok),
    }


def _data_start(path):
    with open(path, "rb") as f:
        raw8 = f.read(8)
        if len(raw8) != 8:
            raise CheckpointIntegrityError("SAFETENSORS_TRUNCATED", str(path))
        return 8 + struct.unpack("<Q", raw8)[0]


def check_frozen_exact_bytes(base_path, cand_path, frozen_prefixes=FROZEN_PREFIXES):
    base = read_safetensors_header(base_path)
    cand = read_safetensors_header(cand_path)
    base_start = _data_start(base_path)
    cand_start = _data_start(cand_path)
    checked = 0
    compared = 0
    changed = []
    missing_frozen = []
    new_frozen = []
    with open(base_path, "rb") as bf, open(cand_path, "rb") as cf:
        for name in sorted(set(base) | set(cand)):
            if not any(name.startswith(p) for p in frozen_prefixes):
                continue
            if name not in base:
                new_frozen.append(name)
                continue
            if name not in cand:
                missing_frozen.append(name)
                continue
            checked += 1
            bo, co = base[name]["data_offsets"], cand[name]["data_offsets"]
            if (
                base[name]["shape"] != cand[name]["shape"]
                or base[name]["dtype"] != cand[name]["dtype"]
            ):
                changed.append(name)
                continue
            blen = bo[1] - bo[0]
            bf.seek(base_start + bo[0])
            cf.seek(cand_start + co[0])
            bbytes = bf.read(blen)
            cbytes = cf.read(co[1] - co[0])
            compared += min(len(bbytes), len(cbytes))
            if bbytes != cbytes:
                changed.append(name)
    ok = not changed and not missing_frozen and not new_frozen
    return {
        "ok": bool(ok),
        "checked_count": checked,
        "bytes_compared": int(compared),
        "changed_keys": changed,
        "missing_frozen_keys": missing_frozen,
        "new_frozen_keys": new_frozen,
        "frozen_prefixes": list(frozen_prefixes),
    }


def _collect_models(report):
    if isinstance(report, list):
        items = report
    elif isinstance(report, dict):
        items = None
        for key in (
            "models",
            "results",
            "policies",
            "evaluations",
            "evaluation",
            "eval",
            "candidates",
        ):
            value = report.get(key)
            if isinstance(value, dict):
                items = [{"name": k, "metrics": v} for k, v in value.items()]
                break
            if isinstance(value, list):
                items = value
                break
        if items is None:
            if isinstance(report.get("baseline_metrics"), dict):
                items = [{"name": "__baseline__", "metrics": report["baseline_metrics"]}]
            else:
                items = [
                    {"name": k, "metrics": v} for k, v in report.items() if isinstance(v, dict)
                ]
    else:
        raise CheckpointIntegrityError("BAD_EVAL_REPORT", "eval_report must be object/list")
    out = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        name = item.get("name", item.get("model", item.get("policy", item.get("key"))))
        metrics = item.get("metrics", item.get("eval", item))
        if isinstance(name, str) and isinstance(metrics, dict):
            out[name] = metrics
    return out


def _metric(metrics, aliases, name):
    found = None
    for key in aliases:
        value = _find_key(metrics, key)
        if value is not None:
            found = value
            break
    if found is None:
        return None
    return _finite(found, name)


def evaluate_offline_gate(
    eval_report,
    baseline_key="base_120k_sft",
    *,
    max_sft_arm_regression_deg=0.03,
    max_sft_grip_regression_mm=0.05,
    max_joint_shift_deg=1.5,
    max_abs_grip_bias_mm=0.40,
):
    limits = {
        "max_sft_arm_regression_deg": float(max_sft_arm_regression_deg),
        "max_sft_grip_regression_mm": float(max_sft_grip_regression_mm),
        "max_joint_shift_deg": float(max_joint_shift_deg),
        "max_abs_grip_bias_mm": float(max_abs_grip_bias_mm),
    }
    for key, value in limits.items():
        if not math.isfinite(value):
            raise CheckpointIntegrityError("BAD_GATE_LIMIT", f"{key} is NaN/Inf")
    models = _collect_models(eval_report)
    if baseline_key not in models and isinstance(eval_report, dict):
        bm = eval_report.get("baseline_metrics")
        if not isinstance(bm, dict) and isinstance(eval_report.get("baseline"), dict):
            bm = eval_report["baseline"]
        if isinstance(bm, dict):
            models[baseline_key] = bm
    if baseline_key not in models:
        raise CheckpointIntegrityError("BASELINE_MISSING", f"{baseline_key!r} not in eval report")
    base = models[baseline_key]
    base_sft = base.get("sft_eval") if isinstance(base.get("sft_eval"), dict) else base
    base_arm = _metric(
        base_sft,
        (
            "sft_arm_mae_deg",
            "arm_mae_deg",
            "sft_arm_error_deg",
            "sft_eval_arm_mae_deg",
            "arm_error_deg",
            "sft_arm_err_deg",
            "arm_err_deg",
        ),
        "baseline arm",
    )
    base_grip = _metric(
        base_sft,
        (
            "sft_grip_mae_mm",
            "grip_mae_mm",
            "sft_grip_error_mm",
            "sft_eval_grip_mae_mm",
            "grip_error_mm",
            "sft_grip_err_mm",
            "grip_err_mm",
        ),
        "baseline grip",
    )
    results = {}
    all_pass = True
    for name, metrics in models.items():
        if name == baseline_key:
            continue
        failed = []
        sft_block = (
            metrics.get("sft_eval") if isinstance(metrics.get("sft_eval"), dict) else metrics
        )
        shift_block = (
            metrics.get("shift_vs_base_120k")
            if isinstance(metrics.get("shift_vs_base_120k"), dict)
            else metrics
        )
        arm = _metric(
            sft_block,
            (
                "sft_arm_mae_deg",
                "arm_mae_deg",
                "sft_arm_error_deg",
                "sft_eval_arm_mae_deg",
                "arm_error_deg",
                "sft_arm_err_deg",
                "arm_err_deg",
            ),
            "candidate arm",
        )
        grip = _metric(
            sft_block,
            (
                "sft_grip_mae_mm",
                "grip_mae_mm",
                "sft_grip_error_mm",
                "sft_eval_grip_mae_mm",
                "grip_error_mm",
                "sft_grip_err_mm",
                "grip_err_mm",
            ),
            "candidate grip",
        )
        explicit_arm_reg = _metric(
            metrics, ("sft_arm_regression_deg", "sft_eval_arm_regression_deg"), "sft arm regression"
        )
        explicit_grip_reg = _metric(
            metrics,
            ("sft_grip_regression_mm", "sft_eval_grip_regression_mm"),
            "sft grip regression",
        )
        joint = _metric(
            shift_block,
            (
                "j2j4_shift_deg",
                "j2_j4_shift_deg",
                "joint_shift_deg",
                "max_joint_shift_deg",
                "joint_shift_max_deg",
                "j2j4_max_shift_deg",
                "j2j4_drift_deg",
                "j2_j4_drift_deg",
                "joint_drift_deg",
            ),
            "joint shift",
        )
        if (
            joint is None
            and isinstance(shift_block.get("per_joint_mae_deg"), list)
            and shift_block["per_joint_mae_deg"]
        ):
            joint = max(_finite(v, "per_joint_mae_deg") for v in shift_block["per_joint_mae_deg"])
        bias = _metric(
            shift_block,
            (
                "grip_signed_mean_mm",
                "grip_bias_mm",
                "abs_grip_bias_mm",
                "max_abs_grip_bias_mm",
                "gripper_bias_mm",
                "grip_bias_abs_mm",
            ),
            "grip bias",
        )
        arm_reg = explicit_arm_reg
        if arm_reg is None:
            if arm is not None and base_arm is not None:
                arm_reg = arm - base_arm
            else:
                failed.append("missing_metric:sft_arm_regression_deg")
        grip_reg = explicit_grip_reg
        if grip_reg is None:
            if grip is not None and base_grip is not None:
                grip_reg = grip - base_grip
            else:
                failed.append("missing_metric:sft_grip_regression_mm")
        if joint is None:
            failed.append("missing_metric:joint_shift_deg")
        else:
            joint = abs(joint)
        if bias is None:
            failed.append("missing_metric:abs_grip_bias_mm")
        else:
            bias = abs(bias)
        if arm_reg is not None and arm_reg > limits["max_sft_arm_regression_deg"]:
            failed.append("sft_arm_regression_deg")
        if grip_reg is not None and grip_reg > limits["max_sft_grip_regression_mm"]:
            failed.append("sft_grip_regression_mm")
        if joint is not None and joint > limits["max_joint_shift_deg"]:
            failed.append("joint_shift_deg")
        if bias is not None and bias > limits["max_abs_grip_bias_mm"]:
            failed.append("abs_grip_bias_mm")
        passed = not failed
        all_pass = all_pass and passed
        results[name] = {
            "pass": bool(passed),
            "failed_rules": failed,
            "metrics": {
                "sft_arm_regression_deg": arm_reg,
                "sft_grip_regression_mm": grip_reg,
                "joint_shift_deg": joint,
                "abs_grip_bias_mm": bias,
            },
        }
    return {
        "baseline_key": baseline_key,
        "models": results,
        "pass": bool(all_pass),
        "limits": limits,
        "diagnostic_only": True,
        "hardware_verified": False,
    }


def _md(report):
    lines = [
        "# Checkpoint integrity & offline eval gate",
        "",
        "> diagnostic_only=true, hardware_verified=false. "
        "Offline diagnostic only; not real-robot acceptance.",
        "",
    ]
    if report.get("sidecars"):
        lines += [
            "## Sidecars",
            "",
            "| checkpoint | ok | missing | empty | invalid |",
            "|---|---|---|---|---|",
        ]
        for key, s in report["sidecars"].items():
            lines.append(f"| {key} | {s['ok']} | {s['missing']} | {s['empty']} | {s['invalid']} |")
    if report.get("header_compare"):
        h = report["header_compare"]
        lines += [
            "",
            "## Safetensors header compare",
            "",
            f"ok={h['ok']}; missing={h['missing_keys']}; new={h['new_keys']}; "
            f"shape_mismatches={h['shape_mismatches']}; "
            f"downcast_count={h['downcast_count']}; "
            f"file_byte_diff={h['file_byte_diff']}",
        ]
    if report.get("frozen_bytes"):
        f = report["frozen_bytes"]
        lines += ["", f"## Frozen exact bytes: ok={f['ok']}, changed={f['changed_keys']}"]
    gate = report.get("eval_gate")
    if gate:
        lines += [
            "",
            "## Offline gate",
            "",
            "| model | pass | failed_rules | arm_reg | grip_reg | joint_shift | grip_bias |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
        for name, r in gate["models"].items():
            m = r["metrics"]
            lines.append(
                f"| {name} | {r['pass']} | {r['failed_rules']} | "
                f"{m['sft_arm_regression_deg']} | {m['sft_grip_regression_mm']} | "
                f"{m['joint_shift_deg']} | {m['abs_grip_bias_mm']} |"
            )
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-ckpt")
    ap.add_argument("--cand-ckpt")
    ap.add_argument("--eval-json")
    ap.add_argument("--baseline-key", default="base_120k_sft")
    ap.add_argument("--output-json")
    ap.add_argument("--output-md")
    ap.add_argument("--strict-gate", action="store_true")
    ap.add_argument(
        "--check-frozen-bytes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="byte-compare frozen VLM tensors (default on)",
    )
    args = ap.parse_args(argv)
    try:
        if not args.base_ckpt and not args.cand_ckpt and not args.eval_json:
            raise CheckpointIntegrityError("NO_INPUT", "provide checkpoints and/or --eval-json")
        if bool(args.base_ckpt) != bool(args.cand_ckpt):
            raise CheckpointIntegrityError(
                "CKPT_PAIR_REQUIRED", "provide both --base-ckpt and --cand-ckpt"
            )
        report = {"diagnostic_only": True, "hardware_verified": False}
        integrity_ok = True
        if args.base_ckpt and args.cand_ckpt:
            sidecars = {
                "base": check_checkpoint_sidecars(args.base_ckpt),
                "cand": check_checkpoint_sidecars(args.cand_ckpt),
            }
            header = compare_safetensors_headers(
                args.base_ckpt + "/model.safetensors", args.cand_ckpt + "/model.safetensors"
            )
            report["sidecars"] = sidecars
            report["header_compare"] = header
            integrity_ok = sidecars["base"]["ok"] and sidecars["cand"]["ok"] and header["ok"]
            if args.check_frozen_bytes:
                frozen = check_frozen_exact_bytes(
                    args.base_ckpt + "/model.safetensors", args.cand_ckpt + "/model.safetensors"
                )
                report["frozen_bytes"] = frozen
                integrity_ok = integrity_ok and frozen["ok"]
        gate = None
        if args.eval_json:
            try:
                eval_report = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))
            except Exception as exc:
                raise CheckpointIntegrityError("EVAL_JSON", f"{args.eval_json}: {exc}") from exc
            gate = evaluate_offline_gate(eval_report, args.baseline_key)
            report["eval_gate"] = gate
        report["integrity_ok"] = bool(integrity_ok)
        report["gate_ok"] = bool(gate["pass"]) if gate is not None else None
        report["strict_gate"] = bool(args.strict_gate)
        if args.output_json:
            p = Path(args.output_json)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if args.output_md:
            p = Path(args.output_md)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(_md(report), encoding="utf-8")
        if not args.output_json and not args.output_md:
            print(json.dumps(report, indent=2), flush=True)
        if not integrity_ok:
            return 2
        if args.strict_gate and gate is not None and not gate["pass"]:
            return 2
        return 0
    except (CheckpointIntegrityError, ValueError, OSError) as exc:
        print(f"error: {exc}", flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
