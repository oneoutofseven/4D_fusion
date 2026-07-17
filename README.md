# EgoMono4D + MonoFusion Ego/Exo 4D Reconstruction

本仓库实现 **4 个固定 Exo + 1 个运动 Ego** 的 MonoFusion 4D Gaussian
重建。默认数据是 Ego-Exo4D take：
`unc_basketball_03-16-23_01_31`。

## 实现内容

- 从五路 frame-aligned 视频抽取同步图像；
- 读取官方逐帧相机标定，保留 Ego 的运动轨迹；
- 使用 EgoMono4D 为移动 Ego 预测时序深度、置信度和飞点掩码；
- GroundingDINO + SAM2 生成多人和篮球联合动态掩码；
- BootsTAPIR 生成动态像素轨迹，DINOv2 生成外观特征；
- DUSt3R 在每个时刻联合处理五个视角，并使用该时刻的 Ego 位姿；
- Ego 使用 EgoMono4D 深度，四路 Exo 使用 MoGE 深度，并统一对齐到 DUSt3R 米制几何；
- 将五路动态轨迹、背景点和外观特征融合为动态/静态 3D Gaussians；
- 用五路 RGB、深度、掩码、轨迹和特征联合优化；
- 导出一个带时间属性的最终融合 PLY。

官方 MonoFusion 后端位于 `third_party/MonoFusion`，本仓库对其数据读取、五相机
几何先验、训练入口和依赖兼容性进行了必要修改。

## 目录结构

```text
src/ego_exo_4d/
├── datasets.py          # Ego-Exo4D 视频、标定与逐帧位姿读取
├── monofusion_data.py   # 五视角图像和 MonoFusion 元数据生成
└── egomono_prior.py     # EgoMono4D 输出恢复与 MonoFusion 先验导出
scripts/
├── run_monofusion_egoexo.py      # 完整流水线入口
├── prepare_monofusion_egoexo.py  # 数据准备子入口
├── export_egomono_priors.py      # Ego 深度/置信度导出
└── export_monofusion_ply.py      # checkpoint 导出单个时序 PLY
third_party/MonoFusion/           # 训练与预处理后端
third_party/EgoMono4D/            # 第一人称视频深度后端
```

## 直接运行

两个后端使用隔离环境，避免 UniDepth/CoTracker 与 MonoFusion 依赖冲突：

```text
MonoFusion: /mnt/sdb/hsy/miniconda3/envs/monofusion/bin/python
EgoMono4D: /mnt/sdb/hsy/miniconda3/envs/egomono4d/bin/python
```

完整流水线：

```bash
cd /mnt/sdb/hsy/xcz/4D_fusion
/mnt/sdb/hsy/miniconda3/envs/monofusion/bin/python \
  scripts/run_monofusion_egoexo.py --stage all
```

各阶段可独立续跑，不需要重复已完成的结果：

```bash
python scripts/run_monofusion_egoexo.py --stage prepare
python scripts/run_monofusion_egoexo.py --stage masks
python scripts/run_monofusion_egoexo.py --stage appearance
python scripts/run_monofusion_egoexo.py --stage geometry
python scripts/run_monofusion_egoexo.py --stage ego
python scripts/run_monofusion_egoexo.py --stage align
python scripts/run_monofusion_egoexo.py --stage train
python scripts/run_monofusion_egoexo.py --stage export
```

`--stage priors` 等价于依次执行 `appearance → geometry → ego → align`。EgoMono4D
只提供 cam00 深度与置信度；融合始终使用 Ego-Exo4D 官方内参和逐帧位姿，不采用单目
模型预测的绝对位姿。默认只使用 GPU 3，以规避本机 GPU 0/2 在 BootsTAPIR 长任务中的
驱动掉线问题。

默认读取五路视频共有的全部 632 帧，每隔 5 帧训练一次，共约 127 个同步时刻。可以用
`--frames` 和 `--train-frame-stride` 调整；`--frames 0` 表示完整视频，它不是只融合几帧
的演示数据。

## 数据与输出

准备后的五路序列：

```text
third_party/MonoFusion/data/images/
├── basketball_undist_cam00/   # moving Ego
├── basketball_undist_cam01/   # Exo 1
├── basketball_undist_cam02/   # Exo 2
├── basketball_undist_cam03/   # Exo 3
└── basketball_undist_cam04/   # Exo 4
```

训练结果：

```text
third_party/MonoFusion/results_unc_basketball_03-16-23_01_31/egoexo5_full/
└── checkpoints/last.ckpt

outputs/egoexo5_full/
└── temporal_fused.ply
```

EgoMono4D 中间先验位于：

```text
third_party/MonoFusion/data/egomono_priors/basketball_undist_cam00/
├── depth/
├── confidence/
├── fly/
└── metadata.json
```

PLY 中静态高斯只写一次，动态高斯按训练时刻写入，并包含 `opacity`、`time` 和
`dynamic` 属性。普通点云查看器会显示完整时序的累积融合结果。

算法细节见 [docs/algorithm.md](docs/algorithm.md)，文件字段见
[docs/output_format.md](docs/output_format.md)。

## Git 与服务器迁移

代码使用 Git 管理；数据集、权重、缓存和训练输出使用 `rsync` 迁移。MonoFusion
和 EgoMono4D 固定为上游子模块，本项目修改保存在 `patches/`，新服务器执行：

```bash
git clone <private-repository-url> 4D_fusion
cd 4D_fusion
bash scripts/bootstrap_third_party.sh
```

详细步骤见 [docs/server_migration.md](docs/server_migration.md)。

## 测试

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

测试覆盖相机标定读取、Ego 运动轨迹以及五路同步记录构建。
