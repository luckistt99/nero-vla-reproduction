# 来源、贡献边界与参考资料

## 本地来源

公开草稿中的模块来自本项目 `tools/` 和 `real2sim_3dgs/`。对应路径、提取时 SHA256 与修改范围见 [source_manifest.json](source_manifest.json)。整理包括包结构、测试导入、单位说明和去除私有机器引用；不将整理工作描述为算法原创。

原工作区包含 AI 辅助编写与人工/主协调者复核记录。来源哈希用于追踪提取和修改，不是独立的权利归属鉴定。原创材料和上游材料的范围见 [许可说明](licensing.md)。

## 方法与生态

- [LeRobot](https://github.com/huggingface/lerobot)：策略、数据与训练生态；本仓库没有打包其源码或模型。
- [RLinf](https://github.com/RLinf/RLinf)：项目后训练适配使用的框架；本仓库没有打包其源码。
- [AWR](https://arxiv.org/abs/1910.00177)：优势加权回归的方法参考；过滤正优势模式只是本项目的一种实验变体。
- [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)：Gaussian PLY 与 SH 表达约定的参考。数学常数、字段和格式兼容不等于取得上游源码再许可权限；正式发布前需核对具体实现来源。
- [Nerfstudio](https://github.com/nerfstudio-project/nerfstudio)：Splatfacto 训练与导出生态。
- [COLMAP](https://github.com/colmap/colmap)、[MuJoCo](https://github.com/google-deepmind/mujoco)：重建和仿真生态。

上述链接用于指明方法/项目来源，不是对本工具或实验的背书。本仓库没有打包上游完整仓库、模型权重、机器人 CAD 或原始训练数据。依赖与引用项目保留各自许可；MIT 范围和图片例外见许可说明。

## 仓库组织依据

- [GitHub repository best practices](https://docs.github.com/en/repositories/creating-and-managing-repositories/best-practices-for-repositories)
- [Python Packaging User Guide: src layout](https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/)

采用 README、贡献说明、变更记录、引用元信息、独立测试和 `src` 包结构。当前版本没有 DOI 或稳定发行版；CI 状态以仓库实际运行记录为准。
