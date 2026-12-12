# 1–2. 示教、数据转换与 π0.5 SFT

## 任务与数据契约

当前插孔任务文本为 `Pick up the cylinder and insert it fully into the matching hole, then release it.`。前七维关节和动作使用 rad，第八维夹爪使用 m。原始臂外图为 1280×720、腕部图为 848×530；历史 SFT 转换后输入分别为 640×360 和 480×300，进入模型后的内部 resize 另由策略配置处理。

插孔示教共 50 条，固定划分 45 train / 5 eval。原始时序、图像、测量状态与实际执行动作需对应，不能用未执行的整块预测替代动作标签。训练集之外的数据不参与 normalizer 拟合。

## 已提供的实现

三个历史源码放在 [reference/sft](../../reference/sft/README.md)：

1. `prepare_cylinder50_formal_20261208.py` 检查原始 CSV、图像、任务与时间间隔；固定划分后转换为 LeRobot 数据；重算训练集状态/动作统计；记录输入哈希。
2. `configure_cylinder50_formal_20261208.py` 为该版本 LeRobot 生成短保存探针和正式训练配置。
3. `train_cylinder50_formal_20261208.py` 严格加载权重，冻结语言模块、训练 vision/projector/action expert；保持可训练参数 FP32 并使用 BF16 autocast，记录梯度与保存清单。

这些脚本依赖历史工程布局和扩展，**并非单靠安装本工具包即可运行**。本稿没有原始插孔数据和完整的版本锁，因此只进行源码整理，不声称已重现 120K 训练。

## 操作顺序

1. 恢复原项目环境和源数据，将根目录与新的实验目录分别设置为 `NERO_PROJECT_ROOT`、`NERO_RUN_DIR`；核对脚本要求的源目录和 batch 标签。公开参考中的标签已匿名化为 `batch_a` / `batch_b`。
2. 对每条 episode 审计图像、单位、时间戳、帧数与结束边界；记录 45/5 的身份映射，不按相邻帧随机切分。
3. 在新的派生目录转换并验证 LeRobot 可读取；核对只有训练 episode 进入状态/动作统计。
4. 在兼容版本中生成配置，先做 2 步训练、保存、完整重载和处理器一致性探针。
5. 通过后再长训；最终对 checkpoint、tokenizer、normalizer、task identity 和源配置一并取哈希。

历史训练核心参数：120K 步、batch 4、lr 峰值 `2.5e-5`、末值 `2.5e-6`、warmup 1000、prediction horizon 50。它们是本项目记录，不是通用最优超参。对应摘要在 [experiment_summaries.json](../../configs/experiment_summaries.json)，该 JSON 不是原生训练配置。

## 验收

- 数据划分无泄漏，训练/验证任务与单位一致，原始文件未修改。
- 可训练参数 dtype 与梯度有限性符合预期；区分“冻结语言”和“冻结整个 VLM”。
- 保存后能严格重载；不能只看权重文件存在或训练 loss 下降。
- 离线预测通过后仍需独立现场评测；本稿不提供插入成功率。
