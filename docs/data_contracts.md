# 输入、单位与输出约定

## Rollout 时间线

输入为一个 run 目录，内部包含 `episode_*` 子目录；每个 episode 至少提供 `timeline.jsonl`。`metadata.json` 与 `summary.json` 可选，提供时必须是有效 JSON 对象。

每行包含 `stream`、`mode`、`mono_ns`：

| 字段 | 约定 |
| --- | --- |
| `mono_ns` | 整数单调时钟，纳秒；不能使用帧号代替 |
| `stream` | `observation`、`command` 或 `event` |
| `mode` | 非空字符串；主要诊断 `policy` 段，区分人工和空闲段 |
| `measured` | observation 的 8D 测量值 |
| `position` | command 的 8D 下发值 |
| `raw_goal` | command 的 8D 策略原始目标 |
| `index` | policy observation/command 的整数索引 |
| `policy_chunk` | 可选块标识，推荐 `{"chunk_id": "segment:block"}` |
| `last_command` | 可选，最近指令的整数索引或 8D 值 |
| `kind` | event 必需的事件名字符串 |

8D 向量的前七维是关节角 **rad**，第八维是夹爪开口 **m**。输出角度为 **deg**，夹爪为 **mm**；速度为 **deg/s**。非有限值、缺字段、无 policy 数据等会产生显式错误。

诊断器支持块标识与元信息回退；缺少可靠分块信息时，不应把估计的块边界当作控制器事实。指令跟踪统计依赖时序对齐策略；停滞与抖动结果依赖阈值。应同时检查单 episode 与聚合结果，避免样本数或轨迹长度不均掩盖异常。

## 数据采样和优势标签

支持 JSON、NPZ/NPY，Parquet 需要额外依赖。推荐先用合成样例理解字段，再适配自己的数据源。典型记录：

```json
{"action":[0,0,0,0,0,0,0,0.03],"state":[0,0,0,0,0,0,0,0.03],"source":"sft","episode":"demo_0","frame_index":0,"advantage_positive":true}
```

训练配置通过 JSON 提供；工具只审计配置，不执行训练。采样审计比较两种语义：

- 未校正数据长度：`p_i = w_i N_i / sum_j(w_j N_j)`。
- 已校正数据长度：`p_i = w_i / sum_j(w_j)`。

它模拟该项目数据加载器的约定；换用其他 sampler 时，应先核对采样实现，不能只凭配置名称判断实际比例。

## AWR 工具

`compute_awr_weights` 的 `exp` 模式对 rollout 使用裁剪的 `exp(A/beta)`；`filtered_positive` 模式仅保留正优势 rollout。随后分组归一化到指定 SFT/rollout 权重总量，因此 `w_max` 是**组归一化前**的裁剪阈值，最终权重不保证小于它。

调用者若按返回权重进行概率采样，再对 batch 使用普通均值即可表达该加权目标；不要未经推导再次乘同一权重。

`detect_empty_grasp_tail_mask` 接收第八维为米的动作，内部转为毫米后与 `close_thresh_mm` 比较。它标记失败/未知成功状态 episode 中的连续小开口动作段，不保证只标记 episode 尾部，也不证明真实空抓。它不处理下游 50 步 chunk 的 mask 传播，训练调用者必须单独处理。

`compute_weighted_flow_and_anchor_loss` 是 NumPy 损失计算参考，接收参数差平方和；不等同于训练器内部按参数数量取均值的 anchor。`gripper_weight=2.5` 是历史默认值，不是经过验证的推荐配置。此仓库不包含 AWR 训练器。

## Checkpoint 检查

可检查 Safetensors 张量名字、shape、dtype 与偏移边界，并对指定冻结前缀进行逐张量字节对比；侧文件要求针对当前 Nero/LeRobot 导出约定。该工具不是通用 Safetensors 实现或完整格式安全验证器，也不检查所有策略层的语义正确性。

离线门禁目前检查 SFT 臂/夹爪回归、相对基线的关节偏移和夹爪偏置；**不检查 recap_val，也不自动给出统计显著性**。默认阈值分别为 0.03°、0.05 mm、1.5°、0.40 mm，可通过 Python API 配置。缺少所需指标会使候选规则失败。没有候选时的聚合结果不能当作候选通过验收。

`--strict-gate` 用于让门禁失败返回非零；完整性失败本身返回非零。checkpoint 审计不运行模型，不证明策略更好。

## 几何

Sim(3) 使用 `x_target = s R x_source + t`；只接受正尺度和 proper rotation。相机位姿为 camera-to-world。Gaussian quaternion 为 **wxyz**，scale 为 **log standard deviation**，opacity 为 **logit**，SH 为 Graphdeco channel-major 布局。具体数组形状以函数和测试为准。

本实现只支持约定的 binary little-endian float PLY 字段布局，不是任意 PLY 转换器。`--real-export` 允许非单位原始四元数和极薄高斯，仍保留数值及往返检查；它不放宽为接受任意损坏文件。

掩码保存为 0/255：0 排除，255 保留。输入图像尺寸必须与掩码一致；有效像素比例检查不等于重建质量验证。
