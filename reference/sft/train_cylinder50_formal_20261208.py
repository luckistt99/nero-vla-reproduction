# Historical reference snapshot; see reference/sft/README.md before use.
"""Official LeRobot trainer with audited task-local PI05 loading and freeze scope."""

from pathlib import Path
import json, os, time, math, hashlib, shutil, inspect
import torch
from safetensors.torch import load_file
from lerobot.scripts import lerobot_train as trainer
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.pi05.processor_pi05 import make_pi05_pre_post_processors

RUN = Path(os.environ["NERO_RUN_DIR"]).resolve()
ROOT = Path(os.environ["NERO_PROJECT_ROOT"]).resolve()
TASK = "Pick up the cylinder and insert it fully into the matching hole, then release it."
scope = {}
steps = 0
gradient_seen = set()
original_save = trainer.save_checkpoint
original_update = trainer.update_policy
original_processors = trainer.make_pre_post_processors


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(16 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def gradient_probe(name):
    def hook(grad):
        if name not in gradient_seen:
            finite = bool(torch.isfinite(grad).all())
            maximum = float(grad.detach().abs().max())
            assert finite and maximum > 0, (name, finite, maximum)
            gradient_seen.add(name)
            scope.setdefault("first_gradients", {})[name] = {"finite": finite, "absmax": maximum}
            write(RUN / "artifacts/training_scope.json", scope)
            print(
                "CYLINDER_GRADIENT "
                + json.dumps({"name": name, "finite": finite, "absmax": maximum}),
                flush=True,
            )
        return grad

    return hook


def strict_frozen_policy(*args, **kwargs):
    cfg = kwargs.get("cfg", args[0] if args else None)
    assert cfg.type == "pi05" and cfg.gradient_checkpointing is False and cfg.compile_model is False
    source = Path(kwargs.get("pretrained_path") or cfg.pretrained_path)
    assert source.is_relative_to(ROOT)
    wanted = cfg.dtype
    cfg.dtype = torch.float32
    try:
        policy = PI05Policy(cfg)
    finally:
        cfg.dtype = wanted
    weights = load_file(str(source / "model.safetensors"))
    if not all(k.startswith("model.") for k in weights):
        weights = policy._convert_openpi_state_dict(weights)
    mismatch = policy.load_state_dict(weights, strict=True)
    del weights
    assert not mismatch.missing_keys and not mismatch.unexpected_keys
    backbone = policy.model.paligemma_with_expert
    pali = backbone.paligemma
    pali.requires_grad_(False)
    pali.model.vision_tower.requires_grad_(True)
    pali.model.multi_modal_projector.requires_grad_(True)
    backbone.gemma_expert.requires_grad_(True)
    backbone.gemma_expert.lm_head.requires_grad_(False)
    for name, param in pali.named_parameters():
        if not param.requires_grad and "norm" not in name:
            param.data = param.data.to(torch.bfloat16)
    backbone.precision = torch.bfloat16
    modules = {
        "language": pali.model.language_model,
        "vision": pali.model.vision_tower,
        "projector": pali.model.multi_modal_projector,
        "action_expert": backbone.gemma_expert,
    }
    for name, module in modules.items():
        scope[name] = {
            "total": sum(p.numel() for p in module.parameters()),
            "trainable": sum(p.numel() for p in module.parameters() if p.requires_grad),
        }
    assert scope["language"]["trainable"] == 0
    for name in ("vision", "projector", "action_expert"):
        assert scope[name]["trainable"] > 0
        if name == "action_expert":
            param = backbone.gemma_expert.model.layers[-1].mlp.down_proj.weight
        else:
            param = next(p for p in modules[name].parameters() if p.requires_grad)
        param.register_hook(gradient_probe(name))
    assert all(p.dtype == torch.float32 for p in policy.parameters() if p.requires_grad)
    scope.update(
        total_trainable=sum(p.numel() for p in policy.parameters() if p.requires_grad),
        checkpoint_loaded_strict=True,
        base_checkpoint=str(source),
        gradient_checkpointing=False,
        language_storage="BF16 except norms",
        trainable_dtype="FP32",
        compute="BF16 autocast",
        task=TASK,
    )
    write(RUN / "artifacts/training_scope.json", scope)
    print("CYLINDER_SCOPE " + json.dumps(scope), flush=True)
    return policy.to(cfg.device)


def task_processors(policy_cfg, pretrained_path=None, **kwargs):
    # Fresh training must use the 45 training episodes' statistics and local tokenizer.
    if pretrained_path and (Path(pretrained_path) / "CHECKPOINT_MANIFEST.json").exists():
        return original_processors(policy_cfg, pretrained_path=pretrained_path, **kwargs)
    assert kwargs.get("dataset_stats") is not None
    return make_pi05_pre_post_processors(policy_cfg, dataset_stats=kwargs["dataset_stats"])


def update_progress(*args, **kwargs):
    global steps
    result = original_update(*args, **kwargs)
    steps += 1
    metrics = result[0]
    loss = float(metrics.loss.val)
    norm = float(metrics.grad_norm.val)
    if not math.isfinite(loss) or not math.isfinite(norm):
        raise FloatingPointError("Nonfinite loss/gradient")
    if steps == 1 or steps % 100 == 0:
        row = {
            "status": "training",
            "step": steps,
            "total_steps": 120000,
            "loss": loss,
            "grad_norm": norm,
            "lr": float(metrics.lr.val),
            "update_s": float(metrics.update_s.avg),
            "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "updated_at": time.time(),
            "pid": os.getpid(),
        }
        write(RUN / "status.json", row)
        print("CYLINDER_PROGRESS " + json.dumps(row), flush=True)
    return result


def save_provenance(*args, **kwargs):
    bound = inspect.signature(original_save).bind(*args, **kwargs)
    bound.apply_defaults()
    result = original_save(*args, **kwargs)
    dest = Path(bound.arguments["checkpoint_dir"]) / "pretrained_model"
    step = int(bound.arguments["step"])
    for source in (
        RUN / "TASK_PROMPT.txt",
        RUN / "artifacts/train_eval_split.json",
        RUN / "artifacts/training_scope.json",
    ):
        shutil.copy2(source, dest / source.name)
    tok = dest / "tokenizer"
    if not tok.exists():
        shutil.copytree(ROOT / "models/pretrained_store/paligemma_tokenizer", tok)
    modelsha = sha(dest / "model.safetensors")
    identity = {
        "task": TASK,
        "step": step,
        "model_sha256": modelsha,
        "dataset": str(RUN / "data/cylinder_insert_50"),
        "dataset_info_sha256": sha(RUN / "data/cylinder_insert_50/meta/info.json"),
        "training_method": "supervised PI05 fine-tuning",
        "follow_api": "move_js",
    }
    write(dest / "task_identity.json", identity)
    for name in ("policy_preprocessor.json", "config.json"):
        p = dest / name
        d = json.loads(p.read_text())
        if name == "config.json":
            d["text_tokenizer_name"] = str(tok)
        else:
            for entry in d.get("steps", []):
                if entry.get("registry_name") == "tokenizer_processor":
                    entry["config"]["tokenizer_name"] = str(tok)
        write(p, d)
    files = {
        p.relative_to(dest).as_posix(): {
            "bytes": p.stat().st_size,
            "sha256": modelsha if p.name == "model.safetensors" else sha(p),
        }
        for p in sorted(dest.rglob("*"))
        if p.is_file() and p.name != "CHECKPOINT_MANIFEST.json"
    }
    write(
        dest / "CHECKPOINT_MANIFEST.json",
        {"complete": True, "step": step, "task": TASK, "files": files, "published_at": time.time()},
    )
    write(
        RUN / "artifacts/latest_checkpoint.json",
        {"step": step, "path": str(dest), "complete": True, "published_at": time.time()},
    )
    print(
        "CYLINDER_CHECKPOINT_COMPLETE " + json.dumps({"step": step, "path": str(dest)}), flush=True
    )
    return result


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.84)
    trainer.make_policy = strict_frozen_policy
    trainer.make_pre_post_processors = task_processors
    trainer.update_policy = update_progress
    trainer.save_checkpoint = save_provenance
    try:
        trainer.main()
    except BaseException as e:
        write(
            RUN / "failure.json",
            {"type": type(e).__name__, "error": str(e), "step": steps, "at": time.time()},
        )
        raise
    else:
        write(RUN / "completed.json", {"steps": steps, "at": time.time()})
