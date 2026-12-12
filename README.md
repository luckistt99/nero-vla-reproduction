# Nero VLA：从数据、SFT 到后训练与 Real2Sim 的复现记录

[![Offline tests](https://github.com/luckistt99/nero-vla-reproduction/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/luckistt99/nero-vla-reproduction/actions/workflows/tests.yml)

记录 Nero 七轴机械臂双视角精细操作项目的实现过程：示教数据、π0.5 SFT、普通/RTC 推理、RECAP 后训练、AWR 排查，以及双相机标定和 3DGS + MuJoCo 探索。配套提供可安装的离线诊断工具、部分流程源码、配置摘要和已有实验记录。

本仓库由 Nero 七轴机械臂项目中的工具整理而来。重点是让“离线误差降低、真机表现却变差”这类问题能够被分解、复查和讨论。

**当前为项目记录与工具预览版 `0.1.0.dev0`，尚未发布稳定版本。完整复现覆盖范围见下文，许可范围见仓库许可说明。**

## 先看完整流程

[复现总路线](docs/reproduction/README.md) 按阶段列出输入、环境、操作、产物与验收。流程为：

```text
硬件与环境 → 示教与分割 → π0.5 SFT → 普通/RTC 推理 → rollout 与人工接管
                                                       ↓
                           returns → value → advantage → CFG / AWR → 离线对照

相机标定 → 手机视频 → SfM → 基座 Sim(3) → 3DGS → 混合渲染 → 仿真验证
```

这是完整项目路线的记录，**当前尚不是可一键复现全部真机结果的发行版**。本地可直接运行的部分、历史源码参考、尚缺的现场适配和资源分别标在 [复现覆盖表](docs/reproduction/coverage.md)。不要将不同日期的环境、checkpoint 或配置混用。

## 可以看到什么

| 模块 | 检查的问题 | 输出或方法 |
| --- | --- | --- |
| Rollout 诊断 | 动作抖动、块边界跳变、停滞、指令跟踪、夹爪开合 | JSON 与 Markdown；时间对齐、分轴统计 |
| 数据审计 | 声明的混合比例是否等于实际采样比例；优势标签与夹爪分布 | 采样权重 × 帧数、按来源/正负标签分层 |
| Checkpoint 审计 | 张量名/shape/dtype 改变、冻结权重变化、导出附件缺失 | Safetensors header 与冻结张量字节对照、可配置离线规则 |
| AWR 基础工具 | 优势加权、SFT 占比归一化、连续闭合动作候选段 | NumPy 实现与合成回归测试；不包含策略训练器 |
| 3DGS 几何 | Sim(3)、各向异性协方差与 SH 方向变化是否一致 | PLY 变换、坐标对齐、往返和方向一致性检查 |
| 场景掩码 | 棋盘格区域排除、有效像素与图像尺寸约定 | 二值掩码与处理清单 |
| 视频与重建流程 | 手机帧时间、SfM 导出、Splatfacto 预检与导出 | 真实 PTS、坐标约定、外部工具调用；完整训练未在本稿重跑 |

## 快速开始

需要 Python 3.11 或更高版本。以下命令在仓库根目录运行。

```bash
python -m venv .venv
```

Windows PowerShell 激活：`.\.venv\Scripts\Activate.ps1`；Linux/macOS 激活：`source .venv/bin/activate`。也可以直接使用该虚拟环境里的 Python，无需激活。

```bash
python -m pip install -e ".[geometry]"
python -m unittest discover -s tests -v
python examples/offline_demo.py --output-dir demo_output
```

样例使用程序生成的轨迹和小型高斯资产，不需要机械臂、相机、模型权重或 GPU。输出包括两组合成轨迹的诊断报告、采样比例对照、AWR 权重摘要及 PLY 契约检查结果。**合成样例只演示工具行为，不是实验成绩。**

只使用 rollout、数据和 checkpoint 工具时，安装 `python -m pip install -e .` 即可；使用 Parquet 输入时另装 `.[parquet]`。完整测试与几何样例需要 `.[geometry]`。实际验证环境见 [验证记录](docs/validation.md)。

## 对自己的数据运行

```bash
nero-rollout-diagnose --run base=path/to/base_run --run candidate=path/to/candidate_run --output-json diagnosis.json --output-md diagnosis.md
nero-checkpoint-audit --base-ckpt path/to/base --cand-ckpt path/to/candidate --output-json integrity.json
nero-checkpoint-audit --eval-json reports/reported_7_checkpoint_metrics.json --output-md gate.md
nero-ply-check --generate-asset demo_output/known.ply --verify-cpu demo_output/known.ply --multi
```

各命令支持 `--help`。输入字段、单位与输出解释见 [数据契约](docs/data_contracts.md)。现有离线门禁默认阈值仅用于本项目初筛，不是通用机器人安全或成功率标准；默认不因指标规则失败返回非零，自动化使用需显式添加 `--strict-gate`。

## 项目案例

- [离线指标与实机退化：7-checkpoint 对照及 AWR 排查](docs/case_study_offline_gap.md)
- [Real2Sim 坐标与渲染验证的边界](docs/real2sim_geometry.md)
- [原始聚合结果 JSON](reports/reported_7_checkpoint_metrics.json) 与 [CSV](reports/reported_7_checkpoint_metrics.csv)

下图左侧为真实相机画面，右侧为已有的 3DGS 背景与动态前景合成预览，按记录位姿对照；它不是策略成功演示，也不证明接触动力学准确。图中包含操作者手部，素材使用范围见 [许可说明](docs/licensing.md)。

![Recorded-pose real versus hybrid-render preview; geometry dimensions are unverified.](docs/assets/real_vs_render_preview.jpg)

## 验证边界

- 核心诊断与合成样例不会连接机器人、相机或服务器；重建 wrapper 的非 dry-run 路径会调用外部训练/导出工具，应单独配置环境与资源。
- 诊断报告保持 `diagnostic_only=true` / `hardware_verified=false`。几何和渲染材料保持 `dimensions_verified=false`。
- 7-checkpoint 表是已有聚合结果，本次没有重跑模型；仓库不提供原始验证帧、权重或完整评测器，不能独立复现该表中的模型指标。
- 夹爪阈值是候选异常信号；闭合指令和小开口均不能单独证明物体抓取失败。
- GPU 渲染检测 hook 仅检查依赖和 PLY，不执行栅格化。测试通过不等于渲染器或实机通过验收。

## 文件组织

```text
src/nero_vla_tools/   核心工具与 geometry 子包
tests/               合成回归测试
examples/            无硬件样例
docs/                方法、案例、验证边界与来源
reports/             已有聚合指标及预览摘要
.github/workflows/   Windows/Linux 多版本测试与视频/SfM 扩展测试
configs/            实验参数摘要与复现资源清单；不是训练器原生配置
reference/sft/      历史数据准备与 SFT 源码参考；需原项目依赖
tests_extended/     需要额外视频/SfM 依赖的测试
```

## 来源、贡献与许可

工具的源码映射与 SHA256 见 [来源清单](docs/source_manifest.json)。上游项目、方法与格式约定见 [来源说明](docs/attribution.md)。本仓库整理的是项目适配和诊断工具，不宣称原创 π0.5、RECAP、AWR、3DGS 或 MuJoCo。

原创代码与文字采用 [MIT License](LICENSE)，图片和上游材料的范围见 [许可说明](docs/licensing.md)。另见 [贡献约定](CONTRIBUTING.md) 与 [变更记录](CHANGELOG.md)。文档中的计划不代表已经完成的实验。
