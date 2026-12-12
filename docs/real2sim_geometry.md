# Real2Sim：坐标、Gaussian 表达与验证边界

## 本仓库实现的部分

几何子包包含多视角点三角化、proper Sim(3) 拟合、PnP 轨迹交叉检查，以及 Gaussian PLY 的变换和数值契约验证。项目整体使用 PyCOLMAP、Splatfacto 与 MuJoCo；本仓库不包含这些上游系统、完整场景或训练资源。

Sim(3) 不能只变换 Gaussian 中心。对于 `x' = sRx+t`：

- 中心为 `mu' = sRmu+t`。
- 协方差为 `Sigma' = s² R Sigma Rᵀ`；实现相应更新 log scale 与 quaternion。
- SH 系数也要匹配方向坐标旋转，否则空间几何正确而观察方向颜色不一致。

实现使用数值 SH 旋转并检查多方向一致性，支持 SH degree 0–3。合成回归测试覆盖非单位尺度、旋转、逆变换、格式字段和异常输入。

## 已有视觉预览

README 中的图来自已有渲染产物，左侧真实相机、右侧混合渲染，使用记录轨迹中的四个姿态。整理时检查了图片和对应 receipt，移除了 receipt 中的服务器路径，仅保留 [预览摘要](../reports/reported_render_preview.json)。本次没有重新运行重建、渲染或机器人。

receipt 记录 340,056 个 Gaussians、臂外 overscan 1310×745 对应原图 1280×720、腕部 overscan 873×552 对应原图 848×530，并报告两路黑边比例为 0。它们是已有 receipt 的数值，不是本次重新测量值。

## 不能据此得出的结论

- 记录位姿重放不等于策略闭环；背景对齐不等于接触动力学正确。
- 真实与渲染图外观相近，不等于达到毫米级插入所需的尺寸、摩擦与控制响应精度。
- 预览中的机械臂和相机支架存在简化；图片中也可见背景和遮挡差异。
- CPU PLY 往返和 SH 一致性检查不代表任意渲染后端实测通过；可选 GPU hook 不执行栅格化。

保持 `hardware_verified=false`、`dimensions_verified=false`。物体尺寸实测、接触与控制辨识，以及任务成功率仍需独立验证。图像使用范围见 [许可说明](licensing.md)。
