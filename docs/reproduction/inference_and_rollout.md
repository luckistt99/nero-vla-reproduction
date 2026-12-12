# 3. 普通/RTC 推理与 rollout 录制

## 控制接口与模型接口

平台为 Nero 七轴从臂、主臂遥操作与两路 Orbbec。项目使用 `move_js` 连续跟随，复位类动作使用 `move_j`。完整控制器、设备权限、租约与故障保位逻辑属于现场适配，当前不随工具包分发。

策略观测包含两路图像和 8D 状态，输出 50 步动作 chunk。**预测 horizon、执行消费步数、发布频率与重新规划时机是不同参数**。历史配置经历多次修改，不能把某次的 45 步消费或融合值当作所有实验的统一设置。

## normal / RTC 对照过程

1. 固定 checkpoint、任务文本、图像处理、normalizer、摆位范围与场景光照。
2. 保存实际生效的 horizon、消费步数、blend、EMA、deadband、控制与策略频率，记录执行路径。
3. 在现场完成控制权、限幅、故障保位和人工接管验证；只有现场操作者确认后启动动作。
4. 交替录制 normal / RTC，保留策略与人工段，给整个原始 trial 分配唯一身份。
5. 按统一标准人工判断是否完全插入、松爪后稳定。发生人工接管的成功必须独立标为 assisted，不能算自主成功。

项目历史中曾发现背景板朝向和自然光与策略退化相关，因此复现时要记录场景条件，并通过固定噪声对照检查视觉与状态贡献，不能仅从机械臂运动推断控制器故障。

## 必须保留的日志

每个 trial 保留 metadata、事件、观测测量、原始策略目标、实际下发值、chunk 身份、单调时间戳、控制模式和人工 outcome。数据 schema 见 [data_contracts.md](../data_contracts.md)。

历史项目共采集 52 条 rollout，按完整 trial 划为 42 train / 10 val；人工纠正段不自动意味着正优势。当前公开草稿只有合成日志生成器，未分发这些真实 rollout。

## 当前可复现的部分

```bash
python examples/offline_demo.py --output-dir demo_output
nero-rollout-diagnose --run smooth=demo_output/smooth --run jitter=demo_output/jitter --output-md demo_output/comparison.md
```

这两条只演示离线分析，不连接硬件。要复现真机推理还需整理最新现场适配、参数快照与实际 checkpoint；本稿未把 12/09 的历史控制脚本当作可部署最新版。
