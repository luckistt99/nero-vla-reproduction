# 6. 双相机标定、3DGS 与混合仿真

## 阶段与资源

1. **内参与手眼。**分别核对臂外、腕部相机的图像尺寸、内参与畸变，采集同步位姿/棋盘格，使用独立留出姿态验证。当前未打包完整采集器、标定数据与现场控制接口。
2. **手机视频导入。**区分带棋盘格锚点与无板背景视频，保留真实 PyAV PTS、旋转元信息、清晰度筛选和帧哈希，不用帧号除 fps 替代 VFR 时间。
3. **SfM。**联合重建并检查注册率、单连通分量和有效稀疏点，导出 Nerfstudio OpenGL c2w 与对齐用 OpenCV c2w。
4. **基座 Sim(3)。**从锚点几何对齐至机器人米制坐标，独立检查 PnP 轨迹及平面外点；避免同一几何既拟合又当独立证明。
5. **Splatfacto。**使用干净背景与 mask，保留坐标和尺度约定；训练与导出后再检查 PLY、协方差和 SH。
6. **混合前景与策略。**将动态机器人/物体前景与背景按真实相机投影合成；尺寸、接触和控制响应实测后再验证任务闭环。

## 已提供的流程源码

- `geometry/ingest_phone_video.py`：视频帧导入与 PTS/尺寸检查。
- `geometry/run_pycolmap_sfm.py`：PyCOLMAP 调用与坐标格式导出。
- `geometry/align_sfm_to_robot_base.py`：三角化、Sim(3) 与交叉核验函数。
- `geometry/run_splatfacto_and_archive.py`：训练/导出命令构建、输入预检、PLY 后处理与校验归档。
- `geometry/generate_scene_masks.py`、`transform_gaussian_ply.py`、`ply_backend_compat.py`：掩码、Gaussian 变换与文件契约。

其中 Splatfacto wrapper 会在非 `--dry-run` 模式启动外部工具；这里未执行该路径。PyCOLMAP wrapper 会在目标输出目录中重建数据库，应为每次运行使用新的输出目录。归档功能不是复现流程的必要步骤，不默认复制到任何 NAS。

## 命令示例

以下均以使用者自己取得的视频、图像和新输出目录为输入，需要对应扩展依赖。不是本稿刚刚重跑的记录。

```bash
python -m nero_vla_tools.geometry.ingest_phone_video --video assets/clean.mp4 --output-dir work/clean --role clean_plate --target-frames 180
python -m nero_vla_tools.geometry.run_pycolmap_sfm --images-dir work/joint_images --output-dir work/sfm --camera-model OPENCV
python -m nero_vla_tools.geometry.run_splatfacto_and_archive --ns-dir work/sfm/nerfstudio --output-dir work/splatfacto --max-num-iterations 30000 --dry-run
```

视频帧、锚点/背景图像合并与 mask 对应关系需要显式清单；上述命令之间不会自动生成这些缺失输入。Splatfacto 训练之前还应确认稀疏点坐标、对齐顺序、auto-orient/scale 和真实镜头畸变。Sim(3) 对齐没有在此给出未经核验的通用 CLI，使用 API 与合成测试作为接口参考。

## 已有结果与限制

项目记录为 240 帧联合注册、180 帧干净背景训练 30K 步、导出 340,056 个 Gaussians；README 提供一张已有记录姿态的真实/渲染对照。完整重建和闭环没有在整理过程中重跑；未分发场景 CAD、全部视频、PLY 或模型权重。

保持 `hardware_verified=false`、`dimensions_verified=false`。合成几何测试、背景视觉对齐、记录姿态回放、策略闭环和插孔成功是不同验收层次，不能互相替代。
