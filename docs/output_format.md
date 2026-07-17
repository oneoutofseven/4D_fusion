# 输出格式

## `checkpoints/last.ckpt`

训练模型的 PyTorch checkpoint，包含：

- 动态前景 Gaussian：规范位置、旋转、尺度、颜色、opacity、DINO 特征和 motion 系数；
- 静态背景 Gaussian；
- 每个时刻的 motion bases；
- 五视角相机缓存；
- 优化器、学习率调度器、epoch 和 global step。

这是保留完整 4D Gaussian 表达和可微渲染能力的主要文件。

## `temporal_fused.ply`

二进制 little-endian PLY。每个顶点包含：

| 属性 | 类型 | 含义 |
|---|---|---|
| `x y z` | float32 | 共享世界坐标中的位置 |
| `red green blue` | uint8 | Gaussian 激活后的 RGB |
| `opacity` | float32 | sigmoid 后的 opacity |
| `time` | int32 | 训练时刻索引；静态背景为 -1 |
| `dynamic` | uint8 | 0 表示静态背景，1 表示动态前景 |

默认最多导出 300 万个点。动态点在不同时刻会重复出现，这是在单个普通 PLY 中保存时序
位置的方式，而不是重复融合错误。需要渲染任意时刻时应加载 checkpoint；PLY 主要用于
快速检查整体几何、颜色、动态范围和离群点。
