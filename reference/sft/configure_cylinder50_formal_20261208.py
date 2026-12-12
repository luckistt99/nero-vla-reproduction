# Historical reference snapshot; see reference/sft/README.md before use.
from pathlib import Path
import json, inspect, os
import torch
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.configs.types import PolicyFeature, FeatureType
from lerobot.configs.train import TrainPipelineConfig
from lerobot.configs.default import DatasetConfig
from lerobot.configs.accelerator import AcceleratorConfig
from lerobot.optim.optimizers import AdamWConfig
from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig

ROOT = Path(os.environ["NERO_PROJECT_ROOT"]).resolve()
RUN = ROOT / "runs/train/pi05_cylinder_insert_50eps_frozen_language_120k_20261208"
base = ROOT / "models/pretrained_store/pi05_base"
policy = PI05Config.from_pretrained(str(base), local_files_only=True)
policy.device = "cuda"
policy.dtype = torch.bfloat16
policy.pretrained_path = base
policy.gradient_checkpointing = False
policy.compile_model = False
policy.freeze_vision_encoder = False
policy.train_expert_only = False
policy.push_to_hub = False
policy.text_tokenizer_name = str(ROOT / "models/pretrained_store/paligemma_tokenizer")
policy.chunk_size = 50
policy.n_action_steps = 45
policy.input_features = {
    "observation.images.external": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 360, 640)),
    "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 300, 480)),
    "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
}
policy.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(8,))}
policy.scheduler_warmup_steps = 1000
policy.scheduler_decay_steps = 120000
for name, steps, save, freq in (("savecheck", 2, 2, 1), ("full", 120000, 30000, 100)):
    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(
            repo_id="local/nero_cylinder_insert_50_20261208",
            root=str(RUN / "data/cylinder_insert_50"),
            video_backend="pyav",
            eval_split=0.1,
            return_uint8=True,
        ),
        policy=policy,
        output_dir=RUN / "output" / name,
        job_name="pi05-cylinder-insert-" + name,
        seed=20261208,
        batch_size=4,
        num_workers=4,
        prefetch_factor=2,
        persistent_workers=True,
        steps=steps,
        env_eval_freq=0,
        eval_steps=10000 if name == "full" else 0,
        max_eval_samples=0,
        log_freq=freq,
        save_freq=save,
        save_checkpoint=True,
        accelerator=AcceleratorConfig(mixed_precision="bf16"),
        use_policy_training_preset=False,
        optimizer=AdamWConfig(
            lr=2.5e-5, betas=(0.9, 0.95), weight_decay=0.01, grad_clip_norm=1.0, fused=True
        ),
        scheduler=CosineDecayWithWarmupSchedulerConfig(
            num_warmup_steps=1000, num_decay_steps=120000, peak_lr=2.5e-5, decay_lr=2.5e-6
        ),
    )
    cfg.save_pretrained(RUN / "configs" / name)
    print("CONFIG", name, RUN / "configs" / name / "train_config.json")
print("METRICS_IMPL")
from lerobot.utils.logging_utils import MetricsTracker

print(inspect.getsource(MetricsTracker.__getattr__))
