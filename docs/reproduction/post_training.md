# 4. RECAP/CFG 与 AWR 后训练

## RECAP 阶段顺序

`原始 trial → 固定 train/val → RLinf 数据导出 → returns → value → advantage → CFG → 策略导出 → 对照评测`。

每个原始 trial 作为完整 episode 保持同一划分，不能把人工/策略 segment 分到两侧。动作窗口不能跨接管边界，段尾填充和 loss mask 要明确；缺尾数据、时间不新鲜或半写入 sidecar 不应被静默接受。

历史链路采用 RLinf 官方回报和价值/优势实现，项目适配处理数据、模型加载、冻结与导出。Value 使用 SigLIP2 和 Gemma-3-270M；此前选择 step1000 完成优势标注。它是具体实验选型，不是任何数据下都应固定的训练步数。

## CFG v2 核心修正

- 从 120K 插孔 SFT 初始化，SFT 只用 45 条训练示教、19,923 帧；rollout 训练侧为 42 条、21,319 帧。
- 实际采样比例为 50:50，需要核对 sampler 是否额外乘数据长度。
- 显式冻结整个 PaliGemma VLM 并固定 `eval()`；只训练约 430M 动作专家及投影参数。
- 保持 FP32 主权重；记录 lr `5e-6`、global batch 16、warmup 500、10K 步。

启动长训前，短探针应检查每组参数的 requires_grad/dtype、逐层更新、冻结权重不变性、实际采样占比与显存。单看 YAML 中的 `train_expert_only=true` 不足以证明代码执行了冻结。

**当前缺项：**本地保留的早期 RLinf 适配快照不能代表后续正式修复版；本稿没有将其作为最新版发布。当前 CFG v2 formal YAML、冻结修复后的完整适配、确切上游扩展锁与策略导出命令还需从实际实验版本整理。因此这里给出流程与审计依据，不提供伪装成已验证的一键后训练脚本。

## AWR 分支

公开草稿提供权重、分组归一化与候选小开口段识别函数，以及合成测试，不提供带已知问题的 v1 GPU 训练器作为默认入口。v1 的 4 个候选没有获得实机部署资格。

v2 仍是待验证方案：FP32 主权重和 anchor、BF16 autocast、夹爪权重 1、显式单位转换、SFT 占比 75%，短跑后在 1250/2500 步评测。`anchor_lambda=1000` 只作为候选；必须结合 loss 定义、参数数目归一化和梯度量级检查，不是既定有效值。

`filtered_positive` 与连续优势 `exp` 模式应单独比较。过滤不能仅凭失败 episode 全删，也不能忽视有效起点的未来 chunk 包含无效帧。修复三个实现问题不等于已证明 AWR 有效，见 [案例记录](../case_study_offline_gap.md)。
