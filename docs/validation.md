# 本地验证记录

本记录描述 2026-12-12 对公开草稿的实际检查，不代表重新完成训练、模型评测或真机验收。

## 环境

Windows，Python 3.13.7，独立虚拟环境；NumPy 2.5.5、SciPy 1.18.1、opencv-python-headless 4.14.0.94、PyAV 19.0.2、PyCOLMAP 4.2.1、pytest 9.2.0、Ruff 0.17.7。本稿源码经过本地安装，不依赖原工程目录的 `sys.path` 注入。

这是已测组合，不表示 `pyproject.toml` 允许的所有版本均已验证。GitHub Actions 已验证 Windows/Linux × Python 3.11/3.13 的四个核心组合，以及 Ubuntu/Python 3.13 的视频/SfM 扩展测试，五个作业全部通过。[首次通过记录](https://github.com/luckistt99/nero-vla-reproduction/actions/runs/48944022432) 对应提交 `4deba83816ef8b386e585d2877e42cb5c2314723`；后续状态以 README 的动态 CI 链接为准。

## 已执行

| 项目 | 命令或范围 | 结果 |
| --- | --- | --- |
| 安装 | 在独立环境安装本地 `.[geometry]`；另安装视频/SfM 与格式工具 | 成功；系统 pip 缓存不可写时改用 `--no-cache-dir` |
| 核心测试 | `python -m unittest discover -s tests -v` | 100 项通过，0 跳过 |
| 扩展测试 | `python -m pytest tests_extended -q` | 3 项通过，含合成视频 PTS 与 SfM 格式导出；未执行真实 SIFT/建图 |
| 样例 | `python examples/offline_demo.py --output-dir demo_output` | 生成诊断、采样占比、AWR 与 PLY 契约报告 |
| 格式 | `ruff format --check src tests tests_extended examples reference` | 27 个 Python 文件符合格式 |
| 静态错误 | `ruff check --select E9,F63,F7,F82 ...` | 通过；这是限定规则集，不宣称完整 lint 全通过 |
| 语法 | 对选定 Python 文件进行 AST 解析 | 通过；历史训练参考脚本未导入执行 |
| 发布内容 | 相对链接、来源哈希、选定文本的私有路径/密钥模式扫描 | 自动检查结果随本地审阅包保存；规则扫描不是完整隐私或归属证明 |

首次核心测试有 4 项失败，来自 OpenCV 在 Windows 中文路径的 filename I/O。公开副本改为 Python 读取字节配合 OpenCV 编解码，并加入中文文件名回归测试；原实验文件保持不变。这一修复也同步到公开的视频导入副本。

本地用于重跑测试的依赖固定列表见 [requirements-tested-windows-py313.txt](requirements-tested-windows-py313.txt)。它仅用于公开工具测试，不是 SFT、RLinf 或 GPU 重建环境锁。

## 未执行

- 真实机器人动作、相机采集或控制器连接。
- 120K SFT、RECAP/CFG/AWR GPU 训练与修复后消融。
- 7-checkpoint 模型预测评测或逐帧指标重算。
- 真实手机素材完整 SfM、Splatfacto 训练、GPU 栅格化或混合策略闭环。
- 物体尺寸测量、接触动力学与插入成功率验证。

保留 `hardware_verified=false`、`dimensions_verified=false`。测试通过只支持上述离线行为。
