# 5. 评测、诊断与候选选择

## 固定预测对照

对每个 checkpoint 使用同一组 episode/帧、相同图像和状态、任务文本、预处理、推理步数和噪声。保存逐帧与逐轴误差，再聚合到 split 和 episode。训练/验证按完整 trial 隔离，必要时按 episode bootstrap；不能把时间相邻帧当独立重复试验。

至少区分：臂动作 MAE、夹爪 MAE/偏置、相对基线的逐轴偏移、夹爪块内变化，以及不同操作阶段。metric 单位、预测 horizon、有效帧 mask、分母和缺失值处理必须随报告给出。

已有 [7-checkpoint JSON](../../reports/reported_7_checkpoint_metrics.json) 是聚合结果，64 帧固定种子协议；原始逐帧结果、帧身份和完整 evaluator 没有随稿提供，因此只支持查看与再次执行规则，不能重现模型预测。此前 413 帧协议另属一次实验，不混算。

## 已公开的工具调用

```bash
nero-checkpoint-audit --eval-json reports/reported_7_checkpoint_metrics.json --output-json demo_output/gate.json --output-md demo_output/gate.md
```

这条命令不会加载模型。默认门禁只覆盖 SFT 回归与相对偏移，不能代替本节要求的双集完整评测；规则与阈值说明见 [数据契约](../data_contracts.md)。

对真实 checkpoint 使用 `--base-ckpt` 和 `--cand-ckpt` 可检查 dtype/shape、附件和冻结参数字节。对录制轨迹使用 `nero-rollout-diagnose` 查看抖动、块边界与测量跟踪。分析输出仍需结合视频和现场记录解释。

## 决策依据

本项目 AWR v1 的 SFT 臂/夹爪和 rollout 夹爪指标退化，维持不部署决定。CFG 的臂 MAE 降低没有解决真机反馈中的空抓问题。负结果与后续分析都应在仓库保留，而不是只展示最优离线数字。

实际成功率必须来自事先规定条件、完成标准和试次数的现场测试。无人工介入的自主成功、人工纠正成功、失败和弃用分别统计；仿真和离线 MAE 不替代这一结果。
