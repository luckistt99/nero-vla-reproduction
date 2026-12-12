# 0. 环境、版本与资源

## 已知项目环境

| 用途 | 已有记录 | 复现要求 |
| --- | --- | --- |
| 插孔 SFT / 真机 π0.5 | LeRobot 0.7.0、项目 PI05 扩展；RTX 5880 Ada 约 49 GB、CUDA 12.4 | 恢复当时扩展与依赖锁，不能只安装同名 PyPI 版本 |
| RECAP 早期独立环境 | RLinf revision `c554a1a7e8616b5070a3133a5823ea1713d607d9`；历史记录 torch 2.7.1 / transformers 4.53.2 / LeRobot 0.3.3 / rlinf-openpi 0.1.1 | 此为早期环境记录；CFG v2 的完整生效配置和依赖仍需从实际运行环境核对 |
| SfM / 3DGS / 仿真 | PyCOLMAP、Nerfstudio Splatfacto、gsplat、MuJoCo | 分环境管理；GPU 训练与渲染的实际版本锁尚未随稿提供 |
| 本工具包 | Python ≥3.11、NumPy；几何部分 SciPy/OpenCV | 当前实际测试环境见 [validation.md](../validation.md) |

不要把不同用途的 LeRobot 版本安装到同一真机环境来“统一依赖”。本工具包的 `pyproject.toml` 只描述公开工具依赖，不是全项目训练环境锁。

## 本地工具安装

按仓库 README 建立虚拟环境。核心安装 `python -m pip install -e .`，完整 CPU 合成测试安装 `python -m pip install -e ".[geometry]"`。

视频/SfM 扩展测试另外需要：

```bash
python -m pip install -e ".[geometry,sfm,extended-tests]"
python -m pytest tests_extended -q
```

该扩展需要平台可用的 PyAV/PyCOLMAP 构建，是否在本机验证以 validation.md 为准。`sfm` extra 不提供 Nerfstudio、CUDA、gsplat、MuJoCo 或模型权重。

## 资源准备

插孔复现依赖合法取得的 π0.5 基座、对应 tokenizer、训练数据与原项目适配。Value 模型还涉及 SigLIP2 与 Gemma-3-270M；需要的模型访问资格由使用者自行取得。不要把访问凭据写进配置或仓库。

建议将资源放在仓库外，用自己的路径配置；保留模型 revision、文件大小和 SHA256。不要在公开文档中记录服务器 IP、账户目录或登录信息。本次整理没有连接训练服务器、下载模型、启动控制器或运行 GPU 实验。
