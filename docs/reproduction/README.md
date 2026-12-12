# 完整复现路线

目标是复现项目的实现与验证过程，并保留失败和未完成阶段。项目适配基于公开模型与框架，不把集成工作表述为原创基础算法。

## 建议阅读顺序

| 阶段 | 输入 → 产物 | 说明 |
| --- | --- | --- |
| 0. 环境与版本 | 软件/硬件清单 → 可核对的独立环境 | [环境与资源](environment.md) |
| 1. 示教与数据 | 双相机、关节、夹爪、动作 → 50 条插孔示教及 45/5 划分 | [数据与 SFT](data_and_sft.md) |
| 2. π0.5 SFT | 基座权重、训练集统计 → 120K checkpoint 与预处理附件 | [数据与 SFT](data_and_sft.md) |
| 3. 真机推理与 rollout | 同一 checkpoint → normal/RTC 对照与接管轨迹 | [部署与录制](inference_and_rollout.md) |
| 4. RECAP/CFG、AWR | rollout 回报、value、优势 → 后训练候选 | [后训练](post_training.md) |
| 5. 验证与排查 | 固定噪声预测、轨迹日志 → 分维度指标与部署决定 | [评测](evaluation.md) |
| 6. Real2Sim | 标定、手机视频、几何 → 对齐的 3DGS 与混合预览 | [Real2Sim](real2sim.md) |

请先看 [复现覆盖与缺项](coverage.md)。当前可直接运行的是合成离线工具与部分几何检查。历史 SFT 脚本提供实现参考，完整真机控制、当前 CFG v2 适配和全部原始资源尚未打包。

## 最小可运行路线

完成根目录 README 的安装后：

```bash
python -m unittest discover -s tests -v
python examples/offline_demo.py --output-dir demo_output
python -m nero_vla_tools.audit_checkpoint_integrity --eval-json reports/reported_7_checkpoint_metrics.json --output-json demo_output/reported_metrics_gate.json
```

第一条验证合成回归；第二条生成工具输入与报告；第三条仅对已有聚合指标执行启发式规则，不重跑模型。带 `--strict-gate` 时，候选失败将返回非零，这是预期筛选结果。

## 每个实验应留下什么

1. 输入资产的版本/哈希、原始 trial 划分与任务文本。
2. 代码 revision、实际依赖版本、完整生效配置与随机种子。
3. 模型加载与冻结范围审计，可训练参数 dtype，短探针结果。
4. 训练日志、保存/重载验证、导出 sidecars 与 checkpoint 哈希。
5. 评测帧和 episode 身份、固定噪声、指标定义、失败样本与人工判定。
6. 明确的证据等级：源码检查、合成测试、录制数据、仿真、现场真机。

资源清单见 [workflow_assets.json](../../configs/workflow_assets.json)。其中未随稿分发的项目会明确标注，不能只靠运行一条命令补齐。

## 项目历史分支

早期三色分拣数据与当前圆柱插孔数据是不同任务。分拣项目的数据链接为 [nero7-color-sort-120-v1](https://huggingface.co/datasets/Luckistt/nero7-color-sort-120-v1)，本稿仅保留项目方提供的链接，未下载或核验当前远端 revision。它不能替代插孔的 50 条示教，也不能据此复现插孔 checkpoint。

后训练不同迭代可能使用不同训练范围和基线。12/09 的 60K/500-step pilot 文档不能代替后续 120K/10K CFG v2 配置；本稿不把旧快照伪装为最新生产代码。
